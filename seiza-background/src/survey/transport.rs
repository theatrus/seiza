//! HTTPS for survey hosts. An index row can select a field and
//! revision, never a hostname, protocol or arbitrary path. No redirects.

use super::{Error, Survey};
use reqwest::{Client, redirect::Policy};
use rustls::{
    DigitallySignedStruct, SignatureScheme,
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    pki_types::{CertificateDer, ServerName, UnixTime, pem::PemObject},
};
use rustls_platform_verifier::Verifier;
use std::{sync::Arc, time::Duration};

pub(super) fn client(survey: Survey) -> Result<Client, Error> {
    let mut client = Client::builder()
        .https_only(true)
        .redirect(Policy::none())
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(90))
        .timeout(Duration::from_secs(300))
        .user_agent(concat!("seiza-background/", env!("CARGO_PKG_VERSION")));
    if survey == Survey::Shassa {
        // Its .gz URL identifies a gzip file even if the origin also
        // specifies an HTTP Content-Encoding.
        client = client.no_gzip();
    }
    if survey == Survey::Mdw {
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let platform = Verifier::new(provider.clone())?;
        let config = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(MdwChain(platform)))
            .with_no_client_auth();
        client = client.tls_backend_preconfigured(config);
    }
    Ok(client.build()?)
}

// mdw.astro.columbia.edu currently serves only the leaf. Some platform
// verifiers cannot retrieve an omitted intermediate. Supply the same
// *untrusted* chain element that the server should send. Leave trust roots,
// identity, time, revocation and signature checks to the platform verifier.
//
// Full public intermediate from the leaf's CA Issuers URL
// http://cert.ssl.com/SSL.com-TLS-I-RSA-R1.cer (SSL.com CP/CPS §9.5).
#[derive(Debug)]
struct MdwChain(Verifier);

impl ServerCertVerifier for MdwChain {
    fn verify_server_cert(
        &self,
        leaf: &CertificateDer<'_>,
        chain: &[CertificateDer<'_>],
        name: &ServerName<'_>,
        ocsp: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let original = self.0.verify_server_cert(leaf, chain, name, ocsp, now);
        if original.is_err()
            && chain.is_empty()
            && name.to_str() == "mdw.astro.columbia.edu"
            && let Ok(issuer) = CertificateDer::from_pem_slice(include_bytes!("ssl-com-r1.pem"))
        {
            return self.0.verify_server_cert(leaf, &[issuer], name, ocsp, now);
        }
        original
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_tls12_signature(message, cert, signature)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_tls13_signature(message, cert, signature)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.supported_verify_schemes()
    }
}
