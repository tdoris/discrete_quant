#!/usr/bin/env Rscript
# Fetch the daily inputs for the real-data studies, using the streamline
# Bloomberg helpers. Writes four CSVs to the output directory (git-ignored):
#
#   universe.csv    ticker,first_seen,last_seen,snapshots   index membership
#   unadjusted.csv  ticker,date,close       raw closes, as 4-decimal strings
#   adjusted.csv    ticker,date,close       Bloomberg split+dividend adjusted closes
#   actions.csv     ticker,ex_date,type,amount   splits and dividends, as reported
#
# The universe is point-in-time: every member of the index on the first
# weekday of each year in the window and on the end date, so instruments that
# later left the index (or were delisted) are included. Instruments are written
# with whatever history Bloomberg returns; the studies choose their own panel.
#
# Usage, from the repository root:
#   Rscript discrete_quant/discrete/tools/fetch_daily.R [index] [out_dir] [start] [end] [actions-only]
#   Rscript discrete_quant/discrete/tools/fetch_daily.R "SPX Index" discrete_quant/discrete/data_sp500
# With a fifth argument "actions-only", prices and the universe are left as
# they are and only actions.csv is fetched again, for the instruments in
# universe.csv.
suppressPackageStartupMessages({library(streamline); library(dplyr)})

args  <- commandArgs(trailingOnly = TRUE)
INDEX <- if (length(args) >= 1) args[1] else "SPX Index"
OUT   <- if (length(args) >= 2) args[2] else file.path("discrete_quant", "discrete", "data_sp500")
START <- if (length(args) >= 3) args[3] else "2022-01-03"
END   <- if (length(args) >= 4) args[4] else "2026-12-16"
CHUNK <- 50
ACTIONS_ONLY <- length(args) >= 5 && args[5] == "actions-only"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

streamline:::bb_establish_connection()

if (!ACTIONS_ONLY) {

# -- point-in-time universe ---------------------------------------------------
years <- seq(as.integer(substr(START, 1, 4)), as.integer(substr(END, 1, 4)))
snaps <- as.Date(sprintf("%d-01-03", years))
snaps <- sort(unique(c(pmax(snaps, as.Date(START)), as.Date(END))))
members <- bind_rows(lapply(snaps, function(d) {
  m <- streamline:::bb_fetch_index_members_and_weights(INDEX, d)
  cat(sprintf("members on %s: %d\n", format(d), nrow(m)))
  m %>% transmute(ticker, date = d)
}))
universe <- members %>% group_by(ticker) %>%
  summarise(first_seen = format(min(date)), last_seen = format(max(date)),
            snapshots = n(), .groups = "drop") %>% arrange(ticker)
write.csv(universe, file.path(OUT, "universe.csv"), row.names = FALSE, quote = TRUE)
# the membership table itself: first/last dates cannot show a gap in membership
write.csv(members %>% transmute(ticker, snapshot = format(date)) %>% arrange(snapshot, ticker),
          file.path(OUT, "membership.csv"), row.names = FALSE, quote = TRUE)
TICKERS <- universe$ticker
cat(sprintf("universe: %d instruments across %d snapshots\n", length(TICKERS), length(snaps)))

chunks <- split(TICKERS, ceiling(seq_along(TICKERS) / CHUNK))
fetch <- function(f, label) {
  bind_rows(lapply(seq_along(chunks), function(i) {
    out <- tryCatch(f(chunks[[i]], START, END) %>% select(ticker, date, close) %>%
                      filter(!is.na(close)),
                    error = function(e) { cat(label, "chunk", i, "failed:", conditionMessage(e), "\n"); NULL })
    cat(sprintf("%s chunk %d/%d\n", label, i, length(chunks)))
    out
  }))
}

# -- prices -------------------------------------------------------------------
unadj <- fetch(streamline:::bb_fetch_unadjusted_ohlcv, "unadjusted")
# closes must sit on a 1/10000 grid for the decimal string to be the exact price
off <- abs(unadj$close - round(unadj$close, 4)) >= 1e-9
if (any(off)) {
  bad <- unique(unadj$ticker[off])
  cat(sprintf("dropping %d instruments with closes off the 4-decimal grid: %s\n",
              length(bad), paste(head(bad, 20), collapse = ", ")))
  unadj <- unadj %>% filter(!ticker %in% bad)
}
cat(sprintf("unadjusted: %d rows, %d instruments\n", nrow(unadj), n_distinct(unadj$ticker)))
unadj %>% mutate(date = format(date), close = sprintf("%.4f", close)) %>%
  write.csv(file.path(OUT, "unadjusted.csv"), row.names = FALSE, quote = FALSE)

adj <- fetch(streamline:::bb_fetch_ohlcv, "adjusted")
cat(sprintf("adjusted:   %d rows, %d instruments\n", nrow(adj), n_distinct(adj$ticker)))
adj %>% mutate(date = format(date), close = sprintf("%.17g", close)) %>%
  write.csv(file.path(OUT, "adjusted.csv"), row.names = FALSE, quote = FALSE)

}  # end of the price section

# -- corporate actions --------------------------------------------------------
if (ACTIONS_ONLY) TICKERS <- read.csv(file.path(OUT, "universe.csv"))$ticker
one <- function(tk) {
  get <- function(f) tryCatch(f(tk), error = function(e) NULL)
  # splits come from the split table only; two dividends of the same size and
  # type on one ex-date are two payments, so rows are never de-duplicated
  dv <- get(streamline:::bb_fetch_dividends)
  if (!is.null(dv) && nrow(dv) && "dividend_type" %in% names(dv)) dv <- dv[dv$dividend_type != "Stock Split", ]
  rows <- bind_rows(get(streamline:::bb_fetch_splits), dv)
  if (is.null(rows) || !nrow(rows) || !"ex_date" %in% names(rows)) return(NULL)
  rows %>% transmute(ticker = tk, ex_date = format(as.Date(ex_date)),
                     type = dividend_type,
                     amount = sub("\\.?0+$", "", formatC(dividend_amount, format = "f", digits = 10)))
}
actions <- bind_rows(lapply(seq_along(TICKERS), function(i) {
  if (i %% 100 == 0) cat(sprintf("actions %d/%d\n", i, length(TICKERS)))
  one(TICKERS[i])
})) %>% filter(!is.na(ex_date)) %>% arrange(ticker, ex_date)
cat(sprintf("actions:    %d rows\n", nrow(actions)))
print(table(actions$type))
write.csv(actions, file.path(OUT, "actions.csv"), row.names = FALSE, quote = TRUE)
