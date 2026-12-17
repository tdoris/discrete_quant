#!/usr/bin/env Rscript
# Fetch the daily inputs for the A1 real-data parity study, using the streamline
# Bloomberg helpers. Writes three CSVs to discrete/data/ (git-ignored):
#
#   unadjusted.csv  ticker,date,close       raw closes, as 4-decimal strings
#   adjusted.csv    ticker,date,close       Bloomberg split+dividend adjusted closes
#   actions.csv     ticker,ex_date,type,amount   splits and dividends, as reported
#
# Usage, from the repository root:   Rscript discrete/tools/fetch_daily.R
suppressPackageStartupMessages({library(streamline); library(dplyr)})

START <- "2022-01-03"
END   <- "2026-12-16"
SYMS <- c("AAPL","MSFT","NVDA","AMZN","GOOGL","GOOG","META","TSLA","AVGO","JPM",
          "BAC","WFC","C","GS","MS","V","MA","XOM","CVX","COP",
          "KO","PEP","PG","WMT","COST","HD","LOW","MCD","CMG","UNH",
          "JNJ","PFE","MRK","ABBV","LLY","CSCO","ORCL","INTC","AMD","DIS")
TICKERS <- paste(SYMS, "US Equity")
OUT <- file.path("discrete", "data")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

streamline:::bb_establish_connection()

unadj <- streamline:::bb_fetch_unadjusted_ohlcv(TICKERS, START, END) %>%
  select(ticker, date, close) %>% filter(!is.na(close))
# closes must sit on a 1/10000 grid for the decimal string to be the exact price
off_grid <- max(abs(unadj$close - round(unadj$close, 4)))
cat(sprintf("unadjusted: %d rows, %d tickers, max distance from 4dp grid %.3g\n",
            nrow(unadj), n_distinct(unadj$ticker), off_grid))
stopifnot(off_grid < 1e-9)
unadj %>% mutate(date = format(date), close = sprintf("%.4f", close)) %>%
  write.csv(file.path(OUT, "unadjusted.csv"), row.names = FALSE, quote = FALSE)

adj <- streamline:::bb_fetch_ohlcv(TICKERS, START, END) %>%
  select(ticker, date, close) %>% filter(!is.na(close))
cat(sprintf("adjusted:   %d rows\n", nrow(adj)))
adj %>% mutate(date = format(date), close = sprintf("%.17g", close)) %>%
  write.csv(file.path(OUT, "adjusted.csv"), row.names = FALSE, quote = FALSE)

one <- function(tk) {
  get <- function(f) tryCatch(f(tk), error = function(e) NULL)
  rows <- bind_rows(get(streamline:::bb_fetch_splits), get(streamline:::bb_fetch_dividends))
  if (is.null(rows) || !nrow(rows)) return(NULL)
  rows %>% transmute(ticker = tk, ex_date = format(as.Date(ex_date)),
                     type = dividend_type,
                     amount = sub("\\.?0+$", "", formatC(dividend_amount, format = "f", digits = 10)))
}
actions <- bind_rows(lapply(TICKERS, one)) %>% distinct() %>%
  filter(!is.na(ex_date)) %>% arrange(ticker, ex_date)
cat(sprintf("actions:    %d rows\n", nrow(actions)))
print(table(actions$type))
write.csv(actions, file.path(OUT, "actions.csv"), row.names = FALSE, quote = TRUE)
