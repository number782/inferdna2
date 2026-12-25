//! Shared model session (engine + tokenizer + chat template + sampling + stop
//! handling + calibration/profile) and an OpenAI-compatible HTTP server.

pub mod server;
pub mod session;
pub mod json_grammar;
pub mod history;

pub use server::{ServerOpts, run_server};
pub use session::{
    GenParams, GenResult, ModelConfigOpts, Session, SendSession, earliest_stop,
};
