//! A picture's color for a display, on the GPU: what a host's present pass
//! does to the compositor's finished picture.

use crate::space::{Intent, OutputSpace, Proof, WorkingSpace};
use bytemuck::{Pod, Zeroable};

/// The WGSL of `to_display(color, mapping)`, the GPU twin of
/// [`WorkingSpace::map_to_display_with`] and, for a mapping with a proof,
/// [`WorkingSpace::proof_on_display`], for a host to include in its present
/// shader.
pub const DISPLAY_SHADER: &str = include_str!("display.wgsl");

/// The `DisplayMapping` uniform [`DISPLAY_SHADER`] reads, laid out as WGSL
/// lays out a uniform struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct DisplayMapping {
    /// The matrix from working light to display light, by columns of four.
    pub matrix: [f32; 12],
    /// The display's luminance weights, then 0 to bring a color inside the
    /// display's gamut with [`Intent::Relative`] or 1 with
    /// [`Intent::Perceptual`].
    pub weights: [f32; 4],
    /// The working space's luminance weights, and a 0.
    pub working_weights: [f32; 4],
    /// For a soft proof, the matrix from working light to light in the
    /// file's space, by columns of four.
    pub to_proof: [f32; 12],
    /// For a soft proof, the matrix from light in the file's space to
    /// display light, by columns of four.
    pub proof_to_display: [f32; 12],
    /// The file's space's luminance weights, then 0 without a proof, 1 for
    /// one with [`Intent::Relative`] or 2 with [`Intent::Perceptual`].
    pub proof_weights: [f32; 4],
}

/// The matrix from linear light in `from` to linear light in `to`, by
/// columns of four.
fn columns(from: OutputSpace, to: OutputSpace) -> [f32; 12] {
    let rows = crate::space::multiply(to.from_xyz(), from.to_xyz());
    let mut matrix = [0.0; 12];
    for (row, values) in rows.iter().enumerate() {
        for (column, value) in values.iter().enumerate() {
            matrix[column * 4 + row] = *value;
        }
    }
    matrix
}

impl DisplayMapping {
    /// The mapping from a picture in `working` to a display whose
    /// primaries are `display`'s.
    pub fn new(working: WorkingSpace, display: WorkingSpace) -> Self {
        let [r, g, b] = display.luma_weights();
        let [wr, wg, wb] = working.luma_weights();
        Self {
            matrix: columns(working.into(), display.into()),
            weights: [r, g, b, 0.0],
            working_weights: [wr, wg, wb, 0.0],
            ..Self::zeroed()
        }
    }

    /// The mapping from a picture in `working` to a display whose
    /// primaries are `display`'s, with `intent` bringing a color inside the
    /// display's gamut. With a `proof`, the display shows the picture as a
    /// file written with it would look.
    pub fn for_screen(
        working: WorkingSpace,
        display: WorkingSpace,
        intent: Intent,
        proof: Option<Proof>,
    ) -> Self {
        let mut mapping = Self::new(working, display);
        mapping.weights[3] = match intent {
            Intent::Relative => 0.0,
            Intent::Perceptual => 1.0,
        };
        let Some(Proof { space, intent }) = proof else {
            return mapping;
        };
        let [r, g, b] = space.luma_weights();
        let kind = match intent {
            Intent::Relative => 1.0,
            Intent::Perceptual => 2.0,
        };
        Self {
            to_proof: columns(working.into(), space),
            proof_to_display: columns(space, display.into()),
            proof_weights: [r, g, b, kind],
            ..mapping
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::GpuContext;

    /// Colors through the shader, read back.
    fn on_gpu(context: &GpuContext, mapping: DisplayMapping, colors: &[[f32; 3]]) -> Vec<[f32; 3]> {
        use wgpu::util::DeviceExt;
        let (device, queue) = context.parts();
        let source = format!(
            "{DISPLAY_SHADER}
            @group(0) @binding(0) var<uniform> mapping: DisplayMapping;
            @group(0) @binding(1) var<storage, read_write> colors: array<vec4f>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3u) {{
                if id.x < arrayLength(&colors) {{
                    colors[id.x] = vec4f(to_display(colors[id.x].rgb, mapping), 1.0);
                }}
            }}"
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("display test"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("display test"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mapping"),
            contents: bytemuck::bytes_of(&mapping),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let padded: Vec<[f32; 4]> = colors.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect();
        let storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("colors"),
            contents: bytemuck::cast_slice(&padded),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let size = storage.size();
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("display test"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: storage.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(colors.len().div_ceil(64) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&storage, 0, &readback, 0, size);
        queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let view = readback.slice(..).get_mapped_range().unwrap();
        let data: Vec<[f32; 4]> = bytemuck::cast_slice(&view).to_vec();
        data.iter().map(|c| [c[0], c[1], c[2]]).collect()
    }

    #[test]
    fn the_gpu_maps_colors_for_a_display_as_the_cpu_does() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no GPU: the display mapping was not checked");
            return;
        };
        // A grid of colors, HDR highlights and colors outside the display.
        let mut colors = Vec::new();
        for r in 0..9 {
            for g in 0..9 {
                for b in 0..9 {
                    colors.push([r as f32 * 0.25, g as f32 * 0.2, b as f32 * 0.15]);
                }
            }
        }
        for (working, display) in [
            (WorkingSpace::Rec2020, WorkingSpace::DisplayP3),
            (WorkingSpace::Rec2020, WorkingSpace::Srgb),
            (WorkingSpace::Srgb, WorkingSpace::Srgb),
        ] {
            let gpu = on_gpu(&context, DisplayMapping::new(working, display), &colors);
            for (color, shown) in colors.iter().zip(&gpu) {
                let cpu = working.map_to_display(*color, display);
                for channel in 0..3 {
                    assert!(
                        (cpu[channel] - shown[channel]).abs() < 1e-4 * cpu[channel].max(1.0),
                        "{working:?} to {display:?}, {color:?}: {cpu:?} on the CPU, {shown:?}"
                    );
                }
            }
        }
        // Every screen intent, alone and with a soft proof of every file, on
        // a screen wider and one narrower.
        let working = WorkingSpace::Rec2020;
        let mut proofs = vec![None];
        for space in OutputSpace::ALL {
            proofs.extend(Intent::ALL.map(|intent| Some(Proof { space, intent })));
        }
        for proof in proofs {
            for intent in Intent::ALL {
                for display in [WorkingSpace::DisplayP3, WorkingSpace::Srgb] {
                    let mapping = DisplayMapping::for_screen(working, display, intent, proof);
                    let gpu = on_gpu(&context, mapping, &colors);
                    for (color, shown) in colors.iter().zip(&gpu) {
                        let cpu = match proof {
                            Some(proof) => working.proof_on_display(*color, proof, display, intent),
                            None => working.map_to_display_with(*color, display, intent),
                        };
                        let near = |channel: usize| {
                            (cpu[channel] - shown[channel]).abs() < 5e-4 * cpu[channel].max(1.0)
                        };
                        assert!(
                            (0..3).all(near),
                            "{proof:?}, {intent} on {display:?}, {color:?}: {cpu:?} on the CPU, {shown:?}"
                        );
                    }
                }
            }
        }
    }
}
