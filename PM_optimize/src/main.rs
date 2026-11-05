//! pm_optimize -- PureMagic's `compile_cliffordt` pipeline with the circuit
//! that enters its final synthesis exported as Clifford+Rz.
//!
//! PureMagic's compiler module (`PureMagic/src/cliffordt`) is included BY
//! PATH, read-only: nothing under PureMagic/ is modified or copied. Its
//! public `compile` runs the whole pipeline (stage 0 phase-polynomial
//! merge, stage 1 gauge collapse, stage 2 windowed resynthesis, gauge
//! collapse again, stage 3 final synthesis, stage 4 Clifford simplification)
//! and reports every stage with a reference to the circuit at that point.
//! This program keeps a copy of the last report before stage 3 -- the
//! Clifford+Rz circuit that final synthesis would turn into Clifford+T --
//! and writes it with PureMagic's own QASM writer; it also writes the final
//! Clifford+T circuit, so the PureMagic arm of an experiment runs on the
//! very same compile.
//!
//!     pm_optimize --epsilon 1e-6 --out-rz DIR_RZ --out-t DIR_T a.qasm b.qasm ...
//!
//! writes DIR_RZ/<stem>.qasm (Clifford+Rz) and DIR_T/<stem>.cliffordt.qasm
//! (Clifford+T) and prints one `RESULT ...` line per input for the driver.

#[allow(dead_code, unused_imports)]
#[path = "../../PureMagic/src/cliffordt/mod.rs"]
mod cliffordt;

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;

use clap::Parser;

use cliffordt::pipeline::{PipelineConfig, compile, total_gate_count, total_rz_count};
use cliffordt::qasm::load_qasm;
use cliffordt::qasm_write::write_qasm;
use cliffordt::qgate_circuit::Circuit;
use cliffordt::stats::{compute_stats, non_basis_ops};

#[derive(Parser, Debug)]
#[command(about = "PureMagic's Clifford+T compiler with the pre-synthesis Clifford+Rz circuit exported")]
struct Args {
    /// Input .qasm file(s) in PureMagic's Clifford+rz vocabulary.
    #[arg(required = true)]
    inputs: Vec<String>,

    /// Directory for <stem>.qasm: the Clifford+Rz circuit entering final synthesis.
    #[arg(long)]
    out_rz: String,

    /// Directory for <stem>.cliffordt.qasm: PureMagic's final Clifford+T circuit.
    #[arg(long)]
    out_t: String,

    /// Per-rotation precision handed to PureMagic's pipeline.
    #[arg(short, long, default_value_t = 1e-6)]
    epsilon: f64,
}

fn stem(input: &str) -> String {
    Path::new(input).file_stem().and_then(|s| s.to_str()).unwrap_or("out").to_string()
}

fn write(circuit: &Circuit, dest: &str) -> std::io::Result<()> {
    let f = File::create(dest)?;
    let mut w = BufWriter::new(f);
    write_qasm(circuit, &mut w)
}

fn main() {
    let args = Args::parse();
    fs::create_dir_all(&args.out_rz).expect("cannot create --out-rz");
    fs::create_dir_all(&args.out_t).expect("cannot create --out-t");
    let config = PipelineConfig { epsilon: args.epsilon, ..PipelineConfig::default() };
    println!("pm_optimize: PureMagic cliffordt pipeline, epsilon={:e}", args.epsilon);

    let mut failures = 0usize;
    for input in &args.inputs {
        println!("== {input}");
        let circuit = match load_qasm(input) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("ERROR {input}: failed to load: {e}");
                failures += 1;
                continue;
            }
        };
        let before = compute_stats(&circuit);
        let rz_in = total_rz_count(&circuit);

        // The last stage report before final synthesis is the circuit we
        // want; the name test (not a fixed stage name) keeps this right
        // when a stage is skipped or runs twice.
        let mut preopt: Option<Circuit> = None;
        let (compiled, error_bound) = compile(&circuit, &config, |report| {
            println!(
                "  [{}] {:.2}s -- gates {}, Rz {}{}",
                report.name,
                report.elapsed.as_secs_f64(),
                total_gate_count(report.circuit),
                total_rz_count(report.circuit),
                report.detail.as_ref().map(|d| format!(" -- {d}")).unwrap_or_default()
            );
            if !(report.name.starts_with("stage 3") || report.name.starts_with("stage 4")) {
                preopt = Some(report.circuit.clone());
            }
        });
        let pre = preopt.unwrap_or_else(|| circuit.clone());
        let pre_stats = compute_stats(&pre);
        let after = compute_stats(&compiled);

        let non_basis = non_basis_ops(&compiled);
        if !non_basis.is_empty() {
            let detail: Vec<String> =
                non_basis.iter().map(|(name, n)| format!("{name}: {n}")).collect();
            eprintln!("WARNING {input}: final circuit is not Clifford+T: {}", detail.join(", "));
        }

        let s = stem(input);
        let dest_rz = format!("{}/{s}.qasm", args.out_rz.trim_end_matches('/'));
        // PureMagic's own suffix: its transpile binary insists on it
        let dest_t = format!("{}/{s}.cliffordt.qasm", args.out_t.trim_end_matches('/'));
        if let Err(e) = write(&pre, &dest_rz) {
            eprintln!("ERROR {input}: failed to write {dest_rz}: {e}");
            failures += 1;
            continue;
        }
        if let Err(e) = write(&compiled, &dest_t) {
            eprintln!("ERROR {input}: failed to write {dest_t}: {e}");
            failures += 1;
            continue;
        }
        println!(
            "RESULT name={s} qubits={} gates_in={} rz_in={} t_in={} cx_in={} \
             gates_opt={} rz_opt={} t_opt={} cx_opt={} \
             gates_T={} t_count={} t_depth={} depth_T={} error_bound={:e}",
            before.qubits, before.gates, rz_in, before.t_count, before.cx_count,
            pre_stats.gates, total_rz_count(&pre), pre_stats.t_count, pre_stats.cx_count,
            after.gates, after.t_count, after.t_depth, after.depth, error_bound
        );
        println!("  wrote {dest_rz}");
        println!("  wrote {dest_t}");
    }
    if failures > 0 {
        eprintln!("{failures} of {} input(s) failed", args.inputs.len());
        std::process::exit(1);
    }
}
