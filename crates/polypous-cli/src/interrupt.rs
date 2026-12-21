//! Ctrl-C handling of the long-running commands (`polyp train`, `polyp generate`; public-api.md
//! §1.4 and §1.5, "CLI"): the first Ctrl-C (SIGINT; Ctrl-C or Ctrl-Break on Windows) cancels a
//! [`CancellationToken`], the second ends the process at once with [`EXIT_INTERRUPTED`]. The
//! handler is installed by the CLI only, never by the library (public-api.md §2 rule 9).

use std::sync::atomic::{AtomicU32, Ordering};

use polypous::CancellationToken;

/// Exit code of a cancelled run (`train`) or generation (`generate`).
pub(crate) const EXIT_CANCELLED: u8 = 4;
/// Exit code after a second Ctrl-C: the process ends at once (128 + SIGINT, as shells report it).
pub(crate) const EXIT_INTERRUPTED: i32 = 130;

/// Installs the Ctrl-C handler: the first cancels `cancel` and prints `message` (a line starting
/// with `Cancelling`) to stderr, the second ends the process.
pub(crate) fn install_ctrl_c(cancel: &CancellationToken, message: &'static str) {
    let cancel = cancel.clone();
    let count = AtomicU32::new(0);
    // `ctrlc` runs this on its own thread, not in the signal handler, so it may print and exit.
    let result = ctrlc::set_handler(move || {
        if count.fetch_add(1, Ordering::SeqCst) == 0 {
            cancel.cancel();
            eprintln!("{message} Press Ctrl-C again to stop at once.");
        } else {
            eprintln!("Stopped.");
            std::process::exit(EXIT_INTERRUPTED);
        }
    });
    if let Err(error) = result {
        tracing::warn!(%error, "could not install the Ctrl-C handler; Ctrl-C ends the process at once");
    }
}
