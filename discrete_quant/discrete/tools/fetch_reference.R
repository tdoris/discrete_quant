#!/usr/bin/env Rscript
# Reference data for an already-fetched daily data directory (see fetch_daily.R):
#
#   factors.csv   ticker,date,factor,operator,flag   Bloomberg's own adjustment factors
#                 (EQY_DVD_ADJUST_FACT), as printed. Used for corporate actions that
#                 cannot be rebuilt exactly from a cash amount or a split ratio:
#                 spin-offs, split-offs, rights, and distributions of other types.
#   sectors.csv   ticker,sector,industry_group        GICS classification (current)
#
# Usage, from the repository root:
#   Rscript discrete_quant/discrete/tools/fetch_reference.R discrete_quant/discrete/data_sp500
suppressPackageStartupMessages({library(streamline); library(Rblpapi); library(dplyr)})

args <- commandArgs(trailingOnly = TRUE)
OUT  <- if (length(args) >= 1) args[1] else file.path("discrete_quant", "discrete", "data_sp500")
TICKERS <- sort(unique(read.csv(file.path(OUT, "unadjusted.csv"))$ticker))
streamline:::bb_establish_connection()

num <- function(x) sub("\\.?0+$", "", formatC(x, format = "f", digits = 10))
factors <- bind_rows(lapply(seq_along(TICKERS), function(i) {
  if (i %% 100 == 0) cat(sprintf("factors %d/%d\n", i, length(TICKERS)))
  x <- tryCatch(bds(TICKERS[i], "EQY_DVD_ADJUST_FACT"), error = function(e) NULL)
  if (is.null(x) || !nrow(x)) return(NULL)
  data.frame(ticker = TICKERS[i], date = format(as.Date(x[["Adjustment Date"]])),
             factor = num(x[["Adjustment Factor"]]),
             operator = as.integer(x[["Adjustment Factor Operator Type"]]),
             flag = as.integer(x[["Adjustment Factor Flag"]]))
})) %>% filter(!is.na(date)) %>% arrange(ticker, date)
write.csv(factors, file.path(OUT, "factors.csv"), row.names = FALSE, quote = TRUE)
cat(sprintf("factors: %d rows, %d instruments\n", nrow(factors), n_distinct(factors$ticker)))
print(table(operator = factors$operator, flag = factors$flag))

chunks <- split(TICKERS, ceiling(seq_along(TICKERS) / 100))
sectors <- bind_rows(lapply(chunks, function(tk) {
  x <- bdp(tk, c("GICS_SECTOR_NAME", "GICS_INDUSTRY_GROUP_NAME"))
  data.frame(ticker = rownames(x), sector = x$GICS_SECTOR_NAME,
             industry_group = x$GICS_INDUSTRY_GROUP_NAME)
})) %>% arrange(ticker)
write.csv(sectors, file.path(OUT, "sectors.csv"), row.names = FALSE, quote = TRUE)
cat(sprintf("sectors: %d instruments\n", nrow(sectors)))
print(table(sectors$sector, useNA = "ifany"))

# volume.csv   ticker,date,volume   daily share volume, for a liquidity control
dates <- range(as.Date(read.csv(file.path(OUT, "unadjusted.csv"))$date))
volume <- bind_rows(lapply(chunks, function(tk) {
  x <- bdh(tk, "PX_VOLUME", dates[1], dates[2])
  bind_rows(lapply(names(x), function(n) {
    if (!nrow(x[[n]])) return(NULL)
    data.frame(ticker = n, date = format(x[[n]]$date), volume = sprintf("%.0f", x[[n]]$PX_VOLUME))
  }))
})) %>% filter(volume != "NA") %>% arrange(ticker, date)
write.csv(volume, file.path(OUT, "volume.csv"), row.names = FALSE, quote = FALSE)
cat(sprintf("volume: %d rows, %d instruments\n", nrow(volume), n_distinct(volume$ticker)))
