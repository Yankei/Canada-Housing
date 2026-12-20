#########################################################################
# Canada Housing Survey (2018-2022) - Housing-Cost Hardship
#########################################################################

# 1. Package bootstrap -- Load tools
pkgs <- c("dplyr", "tidyr", "caret", "glmnet", "ranger", "PRROC", "pROC")
for (p in pkgs) {
  if (!require(p, character.only = TRUE)) {
    install.packages(p, repos = "https://cloud.r-project.org")
    library(p, character.only = TRUE)
  }
}

dir.create("outputs", showWarnings = FALSE)



# 2. Auto-unzip bundled archive if needed (relative paths only)
zip_path    <- file.path("data", "archive.zip")
extract_dir <- file.path("data", "extracted")

if (!dir.exists(extract_dir) ||
    length(list.files(extract_dir, pattern = "\\.csv$")) < 3) {
  dir.create(extract_dir, recursive = TRUE, showWarnings = FALSE)
  unzip(zip_path, exdir = extract_dir)
}



# 3. Load and align common columns across 2018, 2021, 2022 waves
read_wave <- function(yr) {
  read.csv(file.path(extract_dir, paste0("chs_", yr, ".csv")),
           stringsAsFactors = FALSE) |>
    mutate(survey_year = yr)
}

waves       <- list(read_wave(2018), read_wave(2021), read_wave(2022))
common_cols <- Reduce(intersect, lapply(waves, names))
chs_all     <- bind_rows(lapply(waves, function(df) df[, common_cols, drop = FALSE]))



# 4. Construct binary target
# Throws out rows where EHA_10 is 6-9 (skipped, refused, or not stated)
# Turn 1 (Very difficult) and 2 (Difficult) into "Yes"
# Turn 3-5 into "No"
chs_model <- chs_all |>
  filter(EHA_10 %in% 1:5) |>
  mutate(
    hardship_flag = factor(ifelse(EHA_10 %in% 1:2, "Yes", "No"),
                           levels = c("No", "Yes")),
    survey_year   = factor(survey_year)
  )



# 5. Clean sentinel/reserved codes using codebook_variables.csv ranges
# Turning the fake numbers into real 'NA' values
vars_cb <- read.csv(file.path(extract_dir, "codebook_variables.csv"),
                    stringsAsFactors = FALSE)

parse_reserved_na <- function(vec, spec) {
  if (is.na(spec) || !nzchar(trimws(spec))) return(vec)
  num_vec <- suppressWarnings(as.numeric(vec))
  if (all(is.na(num_vec)) && !all(is.na(vec))) return(vec)
  
  # Match patterns like "6 THRU 9" or "9999999.96 THRU 9999999.99"
  m <- regmatches(spec, regexec("([0-9.]+)\\s+THRU\\s+([0-9.]+)", spec))[[1]]
  if (length(m) == 3) {
    lo <- as.numeric(m[2])
    hi <- as.numeric(m[3])
    num_vec[!is.na(num_vec) & num_vec >= lo & num_vec <= hi] <- NA_real_
    return(num_vec)
  }
  vec
}

predictor_candidates <- setdiff(
  names(chs_model),
  c("EHA_10", "EHA_10A", "EHA_10B", "EHA_25", "PEHA_05A", "PEHA_05B",
    "PEHA_05C", "PEHA_15", "PSTIR_GR", "PCHN", "PDV_SHCO", "PDWS_10C",
    "POWN_80", "PFWEIGHT", "PUMFID", "HHID", "CASEID", "hardship_flag", "survey_year")
)

for (col in predictor_candidates) {
  spec_rows <- vars_cb$reserved_codes[vars_cb$variable == col]
  spec_rows <- spec_rows[!is.na(spec_rows) & nzchar(trimws(spec_rows))]
  if (length(spec_rows) > 0) {
    chs_model[[col]] <- parse_reserved_na(chs_model[[col]], spec_rows[1])
  }
}



# 6. Weighted EDA summary (saved for report.Rmd)
eda_by_year <- chs_model |>
  group_by(survey_year) |>
  summarise(
    n_unweighted      = n(),
    unweighted_rate   = mean(hardship_flag == "Yes"),
    weighted_rate     = sum(PFWEIGHT * (hardship_flag == "Yes"), na.rm = TRUE) /
      sum(PFWEIGHT, na.rm = TRUE),
    .groups = "drop"
  )
saveRDS(eda_by_year, file.path("outputs", "eda_by_year.rds"))



# 7. Stratified 80/20 train/test split (no leakage columns)
set.seed(42)
train_idx <- createDataPartition(chs_model$hardship_flag, p = 0.80, list = FALSE)

feat_cols <- c("survey_year", predictor_candidates)
train_df  <- chs_model[train_idx, c(feat_cols, "hardship_flag"), drop = FALSE]
test_df   <- chs_model[-train_idx, c(feat_cols, "hardship_flag"), drop = FALSE]

# Simple median/mode imputation fit strictly on training data
for (col in feat_cols) {
  if (is.numeric(train_df[[col]])) {
    med <- median(train_df[[col]], na.rm = TRUE)
    if (is.na(med)) med <- 0
    train_df[[col]][is.na(train_df[[col]])] <- med
    test_df[[col]][is.na(test_df[[col]])]   <- med
  } else {
    train_df[[col]] <- as.character(train_df[[col]])
    test_df[[col]]  <- as.character(test_df[[col]])
    train_df[[col]][is.na(train_df[[col]]) | train_df[[col]] == ""] <- "Missing"
    test_df[[col]][is.na(test_df[[col]])   | test_df[[col]] == ""]   <- "Missing"
    lvls <- unique(train_df[[col]])
    train_df[[col]] <- factor(train_df[[col]], levels = lvls)
    test_df[[col]]  <- factor(test_df[[col]],  levels = lvls)
  }
}



# 8. Model 1: Regularized Logistic Regression (glmnet)
x_train <- model.matrix(hardship_flag ~ ., data = train_df)[, -1]
x_test  <- model.matrix(hardship_flag ~ ., data = test_df)[, -1]
y_train <- ifelse(train_df$hardship_flag == "Yes", 1, 0)
y_test  <- ifelse(test_df$hardship_flag == "Yes", 1, 0)

set.seed(42)
cv_glm <- cv.glmnet(x_train, y_train, family = "binomial", alpha = 0.5, nfolds = 5)
prob_glm <- as.numeric(predict(cv_glm, newx = x_test, s = "lambda.min", type = "response"))



# 9. Model 2: Random Forest (ranger)
set.seed(42)
rf_fit <- ranger(
  hardship_flag ~ .,
  data = train_df,
  num.trees = 300,
  probability = TRUE,
  respect.unordered.factors = "order",
  num.threads = max(1, parallel::detectCores() - 1)
)
prob_rf <- predict(rf_fit, data = test_df)$predictions[, "Yes"]




# 10. Metrics helper (PR-AUC, ROC-AUC, F1 at 0.5)
eval_probs <- function(name, y_true, probs) {
  pr  <- pr.curve(scores.class0 = probs[y_true == 1],
                  scores.class1 = probs[y_true == 0], curve = FALSE)
  roc <- pROC::roc(y_true, probs, quiet = TRUE)
  pred_cls <- ifelse(probs >= 0.5, 1, 0)
  tp <- sum(pred_cls == 1 & y_true == 1)
  fp <- sum(pred_cls == 1 & y_true == 0)
  fn <- sum(pred_cls == 0 & y_true == 1)
  f1 <- ifelse((2 * tp + fp + fn) == 0, 0, (2 * tp) / (2 * tp + fp + fn))
  data.frame(Model = name, PR_AUC = pr$auc.integral,
             ROC_AUC = as.numeric(pROC::auc(roc)), F1 = f1)
}

metrics_tbl <- rbind(
  eval_probs("ElasticNet_glmnet", y_test, prob_glm),
  eval_probs("RandomForest_ranger", y_test, prob_rf)
)
print(metrics_tbl)
saveRDS(metrics_tbl, file.path("outputs", "model_metrics.rds"))


# 11. EDA & model comparison plots for report.Rmd
eda_df <- readRDS(file.path("outputs", "eda_by_year.rds"))
metrics_df <- readRDS(file.path("outputs", "model_metrics.rds"))

p_eda <- ggplot(eda_df, aes(x = factor(survey_year), y = weighted_rate)) +
  geom_col(width = 0.55) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  labs(
    title = "Weighted Housing-Cost Hardship Rate by CHS Cycle",
    subtitle = "EHA_10 ('Very difficult' or 'Difficult') among valid respondents",
    x = "Survey Cycle",
    y = "Weighted Hardship Rate"
  ) +
  theme_minimal()
ggsave(file.path("outputs", "fig_hardship_by_year.png"), p_eda, width = 6.5, height = 4, dpi = 300)

metrics_long <- tidyr::pivot_longer(
  metrics_df,
  cols = c("PR_AUC", "ROC_AUC", "F1"),
  names_to = "Metric",
  values_to = "Value"
)
p_models <- ggplot(metrics_long, aes(x = Metric, y = Value, fill = Model)) +
  geom_col(position = "dodge", width = 0.65) +
  ylim(0, 1) +
  labs(
    title = "Held-Out Test Set Performance (80/20 Stratified Split)",
    x = NULL,
    y = "Score"
  ) +
  theme_minimal()
ggsave(file.path("outputs", "fig_model_comparison.png"), p_models, width = 6.5, height = 4, dpi = 300)