### ASAP Clustering script
options(echo=F)
args <- commandArgs(trailingOnly = TRUE)

### Libraries
suppressPackageStartupMessages(require(jsonlite))
suppressPackageStartupMessages(require(ggplot2))

### Set message() to output in standard output (instead of error output)
sink(stdout(), type = "message")

### Functions
error_json <- function(displayed) {
  stats <- list()
  stats$displayed_error = displayed
  message(toJSON(stats, method="C", auto_unbox=T))
  quit(save = "no")
}

### Default Parameters
set.seed(42)
mode <- args[1]
model_dir <- args[2]
if(!endsWith(model_dir, suffix = "/")) model_dir <- paste0(model_dir, "/")
if(!file.exists(model_dir)) error_json("The model folder does not exist!")

### Models: a power law, log(y) ~ log(nber_cols) + log(nber_rows), saved as list(type = "loglog", model = <lm>). Its
### predictions are never negative; the earlier linear lm(y ~ nber_cols * nber_rows) went below 0 for inputs smaller
### than most benchmarked runs (shown as "0s" / "0 B"). Models saved before are plain lm objects, still read as linear.
fit_loglog <- function(d, y) {
  d <- d[!is.na(d[[y]]) & d[[y]] > 0 & !is.na(d$nber_rows) & d$nber_rows > 0 & !is.na(d$nber_cols) & d$nber_cols > 0, ]
  if (nrow(d) < 3) return(NULL)
  f <- if (length(unique(d$nber_rows)) > 1) stats::as.formula(paste0("log(", y, ") ~ log(nber_cols) + log(nber_rows)"))
       else stats::as.formula(paste0("log(", y, ") ~ log(nber_cols)"))
  list(type = "loglog", model = lm(f, data = d))
}

predict_model <- function(obj, newdata) {
  if (is.list(obj) && identical(obj$type, "loglog")) return(exp(as.numeric(predict(obj$model, newdata = newdata))))
  as.numeric(predict(object = obj, newdata = newdata))
}

### Running mode 1 or 2
if (mode == "build"){
  input_json <- args[3]
  if(!file.exists(input_json)) error_json("The input JSON file does not exist!")
  data.json <- read_json(input_json, simplifyVector = TRUE)
  for(i in 1:nrow(data.json)){ # For every method
    data.runs <- data.json[i, "runs"][[1]]
    data.runs$nber_cols <- as.numeric(data.runs$nber_cols)
    data.runs$nber_rows <- as.numeric(data.runs$nber_rows)
    
    # 1. Predicting t (seconds), 2. predicting RAM (m, KB)
    for (y in c("t", "m")) {
      if (is.null(data.runs[[y]])) next
      data.runs[[y]] <- as.numeric(data.runs[[y]])
      fit <- fit_loglog(data.runs, y)
      if (!is.null(fit)) saveRDS(fit, file = paste0(model_dir, "model_", data.json[i, "std_method_id"], ".", y, ".rds"))
    }
  }
} else if (mode == "predict"){
  std_method_id <- as.integer(args[3])
  nber_rows <- as.integer(args[4])
  nber_cols <- as.integer(args[5])
  
  predict_df <- data.frame(nber_rows = nber_rows, nber_cols = nber_cols, m = NA, t = NA)
  
  model.path <- paste0(model_dir, "model_",std_method_id,".t.rds")
  predicted_t <- NA
  if(file.exists(model.path)){
    lm.model <- readRDS(file = model.path)
    predicted_t <- NA
    tryCatch ({ predicted_t <<- predict_model(lm.model, predict_df) }, warning = function(cond){})
  }

  model.path <- paste0(model_dir, "model_",std_method_id,".m.rds")
  predicted_m <- NA
  if(file.exists(model.path)){
    lm.model <- readRDS(file = model.path)
    predicted_m <- NA
    tryCatch ({ predicted_m <<- predict_model(lm.model, predict_df) }, warning = function(cond){})
  }
  
  # Generate default JSON file
  if(!is.na(predicted_m) & predicted_m < 0) predicted_m <- 0
  if(!is.na(predicted_t) & predicted_t < 0) predicted_t <- 0
  
  stats <- list()
  stats$predicted_ram <- round(predicted_m)
  stats$predicted_time <- round(predicted_t)
  #write(jsonlite::toJSON(stats, method="C", auto_unbox=T, digits = NA), file = paste0(output_dir, "output.json"), append=F)
  message(jsonlite::toJSON(stats, method="C", auto_unbox=T, digits = NA))
}

