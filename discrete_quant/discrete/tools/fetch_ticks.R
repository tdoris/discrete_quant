#!/usr/bin/env Rscript
# Fetch intraday trade ticks and one-minute quote bars for the intraday studies.
#
# Tick history is not permitted on the server Bloomberg connection that the
# streamline helpers use; it comes through the Bloomberg terminal tunnel on
# localhost:8194 (the same route as apps/intraday/tools/arrival_ticks.R).
# Bloomberg keeps roughly 140 trading days of ticks. Run under a shell timeout:
# the call hangs when the tunnel is down.
#
# Output, one pair of files per instrument and day, in the output directory
# (git-ignored):
#   trades_<TICKER>_<YYYY-MM-DD>.csv.gz   time,price,size,cond
#       time  = seconds since 1970-01-01 UTC (Bloomberg tick times are whole seconds)
#       price = decimal string with 4 places, exactly as printed
#       rows are in the order Bloomberg returns them (the tape order within a second)
#   quotes_<TICKER>_<YYYY-MM-DD>.csv.gz   time,bid,ask    one-minute closing bid and ask
#
# Usage, from the repository root:
#   Rscript discrete_quant/discrete/tools/fetch_ticks.R [out_dir] [days] [end_date]
suppressPackageStartupMessages({library(Rblpapi); library(data.table)})

args <- commandArgs(trailingOnly = TRUE)
OUT  <- if (length(args) >= 1) args[1] else file.path("discrete_quant", "discrete", "data_ticks")
DAYS <- if (length(args) >= 2) as.integer(args[2]) else 20L
END  <- as.Date(if (length(args) >= 3) args[3] else "2026-12-16")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

# a spread of price levels and liquidity, fixed before any result was seen
TICKERS <- c("F", "T", "PFE", "INTC", "BAC", "KO", "CSCO", "XOM", "JPM", "DIS",
             "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "COST", "LLY", "GS",
             "CMG", "AMCR", "KEY", "HPE")
TICKERS <- paste(TICKERS, "US Equity")

con <- blpConnect(host = "localhost", port = 8194L)

# trading days: weekdays on which the first instrument has daily bars
cal <- bdh(TICKERS[1], "PX_LAST", start.date = END - 3 * DAYS, end.date = END)
days <- tail(as.Date(cal$date), DAYS)
cat(sprintf("%d instruments, %d days: %s to %s\n", length(TICKERS), length(days),
            format(min(days)), format(max(days))))

session <- function(d) {
  open  <- as.POSIXct(paste(format(d), "09:30:00"), tz = "America/New_York")
  close <- as.POSIXct(paste(format(d), "16:00:00"), tz = "America/New_York")
  attr(open, "tzone") <- "UTC"; attr(close, "tzone") <- "UTC"
  list(open = open, close = close)
}

for (tk in TICKERS) for (i in seq_along(days)) {
  d <- days[i]; s <- session(d); stem <- sprintf("%s_%s.csv.gz", sub(" US Equity", "", tk), format(d))
  ft <- file.path(OUT, paste0("trades_", stem)); fq <- file.path(OUT, paste0("quotes_", stem))
  if (!file.exists(ft)) {
    x <- tryCatch(getTicks(tk, "TRADE", startTime = s$open, endTime = s$close, tz = "UTC",
                           returnAs = "data.frame"),
                  error = function(e) { cat(tk, format(d), conditionMessage(e), "\n"); NULL })
    if (!is.null(x) && nrow(x)) {
      x <- x[is.finite(x$value) & x$value > 0, ]
      cc <- if ("condcode" %in% names(x)) as.character(x$condcode) else rep("", nrow(x))
      cc[is.na(cc)] <- ""
      out <- data.table(time = as.integer(as.numeric(x$times)), price = sprintf("%.4f", x$value),
                        size = as.integer(x$size), cond = gsub(",", " ", cc, fixed = TRUE))
      # the decimal string is the exact price only if the print sits on a 1/10000 grid
      off <- sum(abs(x$value - round(x$value, 4)) >= 1e-9)
      if (off) {
        # writing four places would silently round these prints: do not write the file
        cat(sprintf("%-18s %s NOT WRITTEN: %d prints finer than 1/10000\n", tk, format(d), off))
      } else {
        fwrite(out, ft)
        cat(sprintf("%-18s %s trades %8d\n", tk, format(d), nrow(out)))
      }
    }
  }
  if (!file.exists(fq)) {
    side <- function(ev) tryCatch(as.data.table(getBars(tk, eventType = ev, barInterval = 1L,
                                                        startTime = s$open, endTime = s$close)),
                                  error = function(e) NULL)
    b <- side("BID"); a <- side("ASK")
    if (!is.null(b) && !is.null(a) && nrow(b) && nrow(a)) {
      q <- merge(b[, .(times, bid = close)], a[, .(times, ask = close)], by = "times")
      fwrite(q[, .(time = as.integer(as.numeric(times)), bid = sprintf("%.4f", bid),
                   ask = sprintf("%.4f", ask))], fq)
    }
  }
}
cat("done\n")
