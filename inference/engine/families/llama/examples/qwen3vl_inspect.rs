use magnitude_artifacts::{gguf::inspect_header, PackageIdentity};
use magnitude_family_llama::inspect_qwen3vl_components;

fn main() {
    let path = std::env::args().nth(1).expect("usage: qwen3vl_inspect MODEL.gguf");
    let directory = inspect_header(path).expect("read GGUF header");
    let identity = "0000000000000000000000000000000000000000000000000000000000000001"
        .parse::<PackageIdentity>()
        .expect("identity");
    match inspect_qwen3vl_components(&directory, None, identity) {
        Ok(definition) => {
            println!(
                "ok family={} blocks={} hidden={} vocab={} axes={}",
                definition.family.0,
                definition.decoder.blocks.len(),
                definition.decoder.hidden,
                definition.decoder.vocabulary,
                definition.inputs.coordinate_axes,
            );
        }
        Err(error) => {
            eprintln!("error {error}");
            std::process::exit(1);
        }
    }
}
