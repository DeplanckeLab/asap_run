## File locks of the project Loom for the v8 R scripts. Sourced first, before hdf5r is loaded.
##
## HDF5 locks a file for as long as it is open: shared while it is read, exclusive while it is written. A step that
## reads /matrix for an hour (cell filtering at 1M cells) then keeps every other step from writing its result into the
## same Loom. So the R scripts open HDF5 files without the HDF5 lock (HDF5_USE_FILE_LOCKING, read once when the
## library loads; hdf5r has no per-file switch) and take the same lock with flock(1) only where it is needed:
##   - before a read: wait until no job writes (shared lock, released at once), then read without a lock;
##   - before a write: exclusive lock, held until the script ends (the system releases it if R crashes).
## flock(1) uses flock(2), the lock HDF5 takes, so the Python scripts (h5py.File(..., locking=False) for reads, the
## HDF5 lock for writes) and asap_web see the same locks.
## Child processes inherit HDF5_USE_FILE_LOCKING: a script must not start an HDF5 writer from R.
## doublet.scoring.v8.R holds a copy of this file (it is mounted alone over older images): keep both in sync.
Sys.setenv(HDF5_USE_FILE_LOCKING = "FALSE")

LOOM_WRITE_LOCKS <- new.env()

# TRUE once no job writes path (waits up to max_wait seconds), FALSE if one still does.
loom_wait_no_writer <- function(path, max_wait) {
  key <- normalizePath(path, mustWork = FALSE)
  if (!is.null(LOOM_WRITE_LOCKS[[key]])) return(TRUE) # this script holds the write lock
  status <- suppressWarnings(system2("flock", c("-s", "-w", as.character(max_wait), shQuote(path), "true"),
                                     stdout = FALSE, stderr = FALSE))
  identical(as.integer(status), 0L)
}

# Takes the exclusive lock of path for the rest of the script (a flock process holds it while its stdin, a pipe from
# R, stays open). TRUE once held, FALSE if other jobs kept the file for max_wait seconds.
loom_lock_for_writing <- function(path, max_wait) {
  key <- normalizePath(path, mustWork = FALSE)
  if (!is.null(LOOM_WRITE_LOCKS[[key]])) return(TRUE)
  p <- processx::process$new("flock", c("-x", "-o", "-w", as.character(max_wait), path, "sh", "-c", "echo locked; exec cat >/dev/null"),
                             stdin = "|", stdout = "|", stderr = NULL, cleanup = TRUE)
  repeat {
    p$poll_io(1000)
    if (any(p$read_output_lines() == "locked")) {
      LOOM_WRITE_LOCKS[[key]] <- p
      return(TRUE)
    }
    if (!p$is_alive()) return(FALSE)
  }
}

# Lock step before opening path in an hdf5r mode; returns the seconds waited, or calls fail(message).
loom_lock <- function(path, mode, max_wait = 14400L, fail = stop) {
  start <- Sys.time()
  ok <- if (mode == "r") {
    loom_wait_no_writer(path, max_wait)
  } else if (mode %in% c("r+", "a") && file.exists(path)) {
    loom_lock_for_writing(path, max_wait)
  } else {
    TRUE # "w", "w-", "x": a new file no other job uses
  }
  if (!ok) fail(paste0("Could not open '", path, "' in mode '", mode, "' after ", max_wait, "s (locked by another job)"))
  as.integer(round(as.numeric(difftime(Sys.time(), start, units = "secs"))))
}
