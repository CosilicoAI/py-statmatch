# Record what R's StatMatch returns for the cases that make_cases.py wrote.
#
#   Rscript run_statmatch.R                  # the installed StatMatch
#   Rscript run_statmatch.R path/to/source   # an unpacked StatMatch source
#
# Output: r_output.csv, one row per recipient and call. Where R draws a donor at
# random, only the distance and the counts are comparable.
suppressMessages({library(proxy); library(lpSolve)})
src <- commandArgs(trailingOnly = TRUE)
if (length(src) == 1) {
  for (f in list.files(file.path(src, "R"), "[.][Rr]$", full.names = TRUE)) source(f)
  version <- read.dcf(file.path(src, "DESCRIPTION"))[, "Version"]
} else {
  suppressMessages(library(StatMatch))
  version <- as.character(packageVersion("StatMatch"))
}
cases <- read.csv("cases.csv", check.names = FALSE)
recs <- read.csv("rec.csv"); dons <- read.csv("don.csv")
rows <- list()
quiet <- function(e) { r <- NULL; capture.output(r <- suppressWarnings(e)); r }
ids <- function(x) as.numeric(sub("^(rec|don)=", "", x))
put <- function(call, class, o, dist, noad = NA, s = NULL) {
  if (is.null(s)) s <- list(min = NA, max = NA, sd = NA, cut = NA)
  rows[[length(rows) + 1]] <<- data.frame(case = x$case, call = call, by_class = class,
    rec = ids(o$mtc.ids[, 1]), don = ids(o$mtc.ids[, 2]), dist = as.numeric(unlist(dist)),
    noad = as.numeric(unlist(noad)), min = s$min, max = s$max, sd = s$sd, cut = s$cut)
}
for (i in seq_len(nrow(cases))) {
  x <- cases[i, ]; v <- c("a", "b", "c")[1:x$n_vars]
  r <- recs[recs$case == x$case, ]; d <- dons[dons$case == x$case, ]
  rownames(r) <- r$id; rownames(d) <- d$id
  for (by in c(FALSE, TRUE)) {
    g <- if (by) "g" else NULL
    for (f in c("Manhattan", "Euclidean", "minimax", "Mahalanobis")) {
      # R stops on a singular covariance matrix.
      o <- tryCatch(quiet(NND.hotdeck(r, d, v, don.class = g, dist.fun = f)), error = function(e) NULL)
      if (is.null(o) || anyNA(unlist(o$dist.rd))) { stopifnot(f == "Mahalanobis"); next }
      put(paste("nnd", f), by, o, o$dist.rd, o$noad)
      o <- quiet(NND.hotdeck(r, d, v, don.class = g, dist.fun = f,
                             constrained = TRUE, constr.alg = "lpSolve", k = x$cap))
      put(paste("constrained", f), by, o, o$dist.rd)
    }
    for (cut in c("rot", "min", "exact", "k.dist", "span")) {
      k <- if (cut %in% names(x)) x[[cut]] else NULL
      o <- quiet(RANDwNND.hotdeck(r, d, v, don.class = g, cut.don = cut, k = k, weight.don = "w"))
      s <- as.data.frame(o$sum.dist)
      put(paste("rand", cut), by, o, s$dist.rd, o$noad, s)
    }
    for (w in c("unweighted", "weighted")) {
      wt <- if (w == "weighted") "w" else NULL
      o <- quiet(rankNND.hotdeck(r, d, "a", don.class = g, weight.rec = wt, weight.don = wt))
      put(paste("rank", w), by, o, o$dist.rd, o$noad)
    }
  }
  o <- quiet(NND.hotdeck(r, d, v))
  fused <- create.fused(r, d, o$mtc.ids, z.vars = "z", dup.x = TRUE, match.vars = v)
  put("fused", FALSE, o, fused$z, NA, list(min = fused$a.don, max = NA, sd = NA, cut = NA))
}
out <- do.call(rbind, rows)
for (col in c("dist", "min", "max", "sd", "cut")) out[[col]] <- signif(out[[col]], 13)
write.csv(out, "r_output.csv", row.names = FALSE, na = "")
writeLines(paste("StatMatch", version, "on", R.version.string), "r_version.txt")
