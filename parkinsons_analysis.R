# ASDS 6303 - Parkinson's Disease Classification Using Voice Biomarkers
# Authors: Semantha Xavier & Manasa Kanakapura Prakash
# Run from the repository root: Rscript parkinsons_analysis.R
# Dataset: UCI Parkinsons (ID 174)

# =====================================================================
# 0. PACKAGES AND SETTINGS
# =====================================================================
packages <- c("readxl", "randomForest", "e1071", "rpart", "pROC")
needed <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(needed)) stop("Please install required packages in the Console first: install.packages(c(",
                         paste(sprintf('"%s"', needed), collapse = ", "), "))")
set.seed(6303)
out_dir <- "results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# =====================================================================
# 1. IMPORT AND VALIDATE DATA
# =====================================================================
excel_file <- file.path("data", "Parkinsons_UCI_Dataset.xlsx")
csv_file <- file.path("data", "parkinsons.data")
if (file.exists(excel_file)) {
  dat <- as.data.frame(readxl::read_excel(excel_file, sheet = "Parkinsons Data",
                                          .name_repair = "minimal"))
} else if (file.exists(csv_file)) {
  dat <- read.csv(csv_file, check.names = FALSE)
} else {
  stop("Dataset missing. Put Parkinsons_UCI_Dataset.xlsx (or the original UCI parkinsons.data) in the data/ folder and run from the repository root.")
}
names(dat) <- make.names(names(dat), unique = TRUE)
if (!all(c("name", "status") %in% names(dat))) stop("Dataset must contain 'name' and 'status'.")
for (nm in setdiff(names(dat), "name")) {
  dat[[nm]] <- suppressWarnings(as.numeric(dat[[nm]]))
}
dat$name <- as.character(dat$name)
dat$subject <- sub("_[0-9]+$", "", dat$name)
if (any(dat$subject == dat$name)) stop("Please check name field: subject ID suffix not found.")
# Note: names yield 32 subject IDs (24 PD, 8 healthy); UCI documents 31 people (23 PD, 8 healthy).
# The healthy count matches, so the extra ID is on the Parkinson's side. Each ID is treated as one person.
if (any(tapply(dat$status, dat$subject, function(x) length(unique(x))) != 1L)) {
  stop("Disease status varies inside a subject ID; please check data.")
}
dat$status <- factor(dat$status, levels = c(0, 1), labels = c("Healthy", "Parkinsons"))
feature_names <- setdiff(names(dat), c("name", "subject", "status"))
stopifnot(length(feature_names) == 22, !anyNA(dat$status),
          all(vapply(dat[feature_names], is.numeric, logical(1))))
print(dim(dat))
print(table(dat$status))
print(table(unique(dat[c("subject", "status")])$status))
write.csv(data.frame(variable = names(dat), missing = colSums(is.na(dat))),
          file.path(out_dir, "missingness.csv"), row.names = FALSE)

# =====================================================================
# 2. EXPLORATORY DATA ANALYSIS
# =====================================================================
summary_by_class <- aggregate(dat[feature_names], list(status = dat$status),
                              mean, na.rm = TRUE)
write.csv(summary_by_class, file.path(out_dir, "mean_by_status.csv"), row.names = FALSE)
subj <- unique(dat[c("subject", "status")])
eda_features <- intersect(c("MDVP.Jitter...", "MDVP.Shimmer", "PPE", "HNR"), feature_names)
if (length(eda_features) < 2L) eda_features <- feature_names[1:4]
cor_mat <- cor(dat[feature_names], use = "pairwise.complete.obs")
write.csv(cor_mat, file.path(out_dir, "feature_correlations.csv"))
# Save figures with base R plotting (avoids ggplot2/S7 legend incompatibilities)
save_png <- function(filename, draw, width=1100, height=800) {
  png(file.path(out_dir, filename), width=width, height=height, res=140)
  tryCatch(draw(), finally=dev.off())
}
plot_recordings <- function() barplot(table(dat$status), col=c("skyblue3","salmon3"),
                                      main="Recordings by disease status", ylab="Count")
plot_subjects <- function() barplot(table(subj$status), col=c("skyblue3","salmon3"),
                                    main="Subject IDs by disease status", ylab="Count")
plot_feature <- function(f) {
  boxplot(dat[[f]] ~ dat$status, col=c("skyblue3","salmon3"),
          main=paste("Voice biomarker:", f), xlab="Status", ylab=f)
}
plot_heatmap <- function() {
  par(mar=c(9,9,4,2))
  pal <- colorRampPalette(c("#2166ac", "white", "#b2182b"))(101)
  image(seq_len(ncol(cor_mat)), seq_len(nrow(cor_mat)), t(cor_mat[nrow(cor_mat):1,]),
        col=pal, zlim=c(-1,1), axes=FALSE,
        main="Voice biomarker correlations", xlab="", ylab="")
  axis(1, at=seq_len(ncol(cor_mat)), labels=colnames(cor_mat), las=2, cex.axis=.48)
  axis(2, at=seq_len(nrow(cor_mat)), labels=rev(rownames(cor_mat)), las=2, cex.axis=.48)
  box()
}
save_png("01_class_balance_recordings.png", plot_recordings)
save_png("02_class_balance_subjects.png", plot_subjects)
for (j in seq_along(eda_features)) {
  local({ f <- eda_features[j]
  save_png(sprintf("03_boxplot_%02d.png", j), function() plot_feature(f)) })
}
save_png("04_correlation_heatmap.png", plot_heatmap, width=1350, height=1150)

# =====================================================================
# 3. PARTICIPANT-LEVEL TRAIN/TEST SPLIT
# =====================================================================
# Stratify by subject STATUS, then select approximately 20% of subjects for test.
subject_status <- unique(dat[c("subject", "status")])
test_subjects <- unlist(lapply(split(subject_status$subject, subject_status$status), function(ids) {
  sample(ids, size = max(1, round(0.20 * length(ids))))
}), use.names = FALSE)
train <- dat[!dat$subject %in% test_subjects, , drop = FALSE]
test  <- dat[ dat$subject %in% test_subjects, , drop = FALSE]
stopifnot(length(intersect(unique(train$subject), unique(test$subject))) == 0)
cat("TRAIN participants:", length(unique(train$subject)),
    "| TEST participants:", length(unique(test$subject)), "\n")
print(table(unique(train[c("subject", "status")])$status))
print(table(unique(test[c("subject", "status")])$status))
write.csv(data.frame(subject = subject_status$subject, status = subject_status$status,
                     split = ifelse(subject_status$subject %in% test_subjects, "Test", "Train")),
          file.path(out_dir, "subject_split.csv"), row.names = FALSE)

# =====================================================================
# 4. MODEL FUNCTIONS
# =====================================================================
# Imputation, scaling, feature selection and PCA are fit ONLY on training data.
glm_warnings <- list()
prepare_features <- function(train_df, new_df, feature_names, method) {
  xtr <- as.matrix(train_df[feature_names]); xnew <- as.matrix(new_df[feature_names])
  storage.mode(xtr) <- storage.mode(xnew) <- "double"
  med <- apply(xtr, 2, median, na.rm = TRUE)
  med[!is.finite(med)] <- 0
  for (j in seq_along(med)) {
    xtr[is.na(xtr[, j]), j] <- med[j]
    xnew[is.na(xnew[, j]), j] <- med[j]
  }
  means <- colMeans(xtr)
  sds <- apply(xtr, 2, sd)
  sds[!is.finite(sds) | sds == 0] <- 1
  xtr <- sweep(sweep(xtr, 2, means), 2, sds, "/")
  xnew <- sweep(sweep(xnew, 2, means), 2, sds, "/")
  selected <- colnames(xtr)
  if (method == "Logistic_Top8") {
    ynum <- as.integer(train_df$status == "Parkinsons")
    scores <- apply(xtr, 2, function(v) suppressWarnings(abs(cor(v, ynum))))
    scores[!is.finite(scores)] <- 0
    selected <- names(sort(scores, decreasing = TRUE))[seq_len(min(8, ncol(xtr)))]
    xtr <- xtr[, selected, drop = FALSE]
    xnew <- xnew[, selected, drop = FALSE]
  }
  if (method == "Logistic_PCA") {
    pca <- prcomp(xtr, center = FALSE, scale. = FALSE)
    k <- min(5, ncol(pca$x))
    xtr <- pca$x[, seq_len(k), drop = FALSE]
    xnew <- predict(pca, xnew)[, seq_len(k), drop = FALSE]
    selected <- colnames(xtr)
  }
  # Formula models require valid R names (source names contain punctuation).
  colnames(xtr) <- colnames(xnew) <- make.names(colnames(xtr), unique = TRUE)
  list(train = as.data.frame(xtr), new = as.data.frame(xnew), selected = selected)
}

fit_predict <- function(train_df, new_df, method) {
  p <- prepare_features(train_df, new_df, feature_names, method)
  xtr <- p$train; xnew <- p$new
  y <- train_df$status
  if (method %in% c("Logistic", "Logistic_Top8", "Logistic_PCA")) {
    df <- data.frame(y = as.integer(y == "Parkinsons"), xtr)
    # Record (rather than hide) separation warnings: 22 correlated predictors can
    # produce fitted probabilities of exactly 0 or 1 in full logistic regression.
    fit <- withCallingHandlers(glm(y ~ ., data = df, family = binomial()),
                               warning = function(w) {
                                 glm_warnings[[length(glm_warnings) + 1]] <<- data.frame(Model = method, Warning = conditionMessage(w))
                                 invokeRestart("muffleWarning")
                               })
    prob <- suppressWarnings(as.numeric(predict(fit, newdata = xnew, type = "response")))
  } else if (method == "Decision_Tree") {
    fit <- rpart::rpart(y ~ ., data = data.frame(y = y, xtr), method = "class",
                        control = rpart::rpart.control(cp = 0.01, minsplit = 8))
    prob <- as.numeric(predict(fit, newdata = xnew, type = "prob")[, "Parkinsons"])
  } else if (method == "Random_Forest") {
    fit <- randomForest::randomForest(x = xtr, y = y, ntree = 400, mtry = max(1, floor(sqrt(ncol(xtr)))))
    prob <- as.numeric(predict(fit, newdata = xnew, type = "prob")[, "Parkinsons"])
  } else if (method == "SVM") {
    # Limitation: e1071 calibrates probabilities with an internal CV over recordings,
    # not subjects, so this calibration step is not participant-grouped.
    fit <- e1071::svm(x = xtr, y = y, kernel = "radial", cost = 1, gamma = 1/ncol(xtr),
                      scale = FALSE, probability = TRUE)
    pred <- predict(fit, newdata = xnew, probability = TRUE)
    prob <- as.numeric(attr(pred, "probabilities")[, "Parkinsons"])
  } else stop("Unknown model")
  # Avoid exactly 0/1 probabilities in downstream calculations.
  prob[!is.finite(prob)] <- mean(y == "Parkinsons")
  prob <- pmin(pmax(prob, 1e-8), 1 - 1e-8)
  list(prob = prob, selected = p$selected)
}

# Aggregate predictions by SUBJECT: each person has equal weight.
to_subject <- function(df, prob) {
  temp <- data.frame(subject = df$subject, status = df$status, prob = prob)
  o <- aggregate(prob ~ subject, temp, mean)
  meta <- unique(temp[c("subject", "status")])
  merge(o, meta, by = "subject", sort = FALSE)
}

score_subjects <- function(subject_df) {
  actual <- factor(subject_df$status, levels = c("Healthy", "Parkinsons"))
  predicted <- factor(ifelse(subject_df$prob >= 0.5, "Parkinsons", "Healthy"),
                      levels = c("Healthy", "Parkinsons"))
  tp <- sum(predicted == "Parkinsons" & actual == "Parkinsons")
  tn <- sum(predicted == "Healthy" & actual == "Healthy")
  fp <- sum(predicted == "Parkinsons" & actual == "Healthy")
  fn <- sum(predicted == "Healthy" & actual == "Parkinsons")
  safe_div <- function(num, den) if (den == 0) NA_real_ else num / den
  precision <- safe_div(tp, tp + fp)
  recall <- safe_div(tp, tp + fn)
  f1 <- if (is.na(precision) || is.na(recall) || precision + recall == 0) NA_real_
  else 2 * precision * recall / (precision + recall)
  auc <- if (length(unique(actual)) < 2) NA_real_ else as.numeric(
    pROC::auc(pROC::roc(response = actual, predictor = subject_df$prob,
                        levels = c("Healthy", "Parkinsons"), direction = "<", quiet = TRUE)))
  data.frame(Accuracy = mean(actual == predicted), Precision = precision,
             Recall = recall, F1 = f1, ROC_AUC = auc,
             TP = tp, TN = tn, FP = fp, FN = fn, Subjects = nrow(subject_df))
}

# =====================================================================
# 5. GROUPED CROSS-VALIDATION
# =====================================================================
# Create stratified folds by subject so no participant leaks across folds.
K <- 4
train_subjects <- unique(train[c("subject", "status")])
train_subjects$fold <- NA_integer_
for (cls in levels(train_subjects$status)) {
  ids <- which(train_subjects$status == cls)
  ids <- sample(ids)
  train_subjects$fold[ids] <- rep(seq_len(K), length.out = length(ids))
}
write.csv(train_subjects, file.path(out_dir, "training_subject_folds.csv"), row.names = FALSE)
methods <- c("Logistic", "Decision_Tree", "Random_Forest", "SVM",
             "Logistic_Top8", "Logistic_PCA")
cv_results <- list()
oof <- list()   # out-of-fold subject-level probabilities, used in Section 6B
for (method in methods) {
  fold_scores <- list()
  for (fold in seq_len(K)) {
    validation_ids <- train_subjects$subject[train_subjects$fold == fold]
    tr <- train[!train$subject %in% validation_ids, , drop = FALSE]
    va <- train[train$subject %in% validation_ids, , drop = FALSE]
    stopifnot(length(intersect(unique(tr$subject), unique(va$subject))) == 0)
    pred <- fit_predict(tr, va, method)
    va_subj <- to_subject(va, pred$prob)
    scores <- score_subjects(va_subj)
    fold_scores[[fold]] <- data.frame(Model = method, Fold = fold, scores)
    oof[[length(oof) + 1]] <- data.frame(Model = method, Fold = fold, va_subj)
  }
  cv_results[[method]] <- do.call(rbind, fold_scores)
}
cv_table <- do.call(rbind, cv_results)
write.csv(cv_table, file.path(out_dir, "cross_validation_fold_metrics.csv"), row.names = FALSE)
metric_cols <- c("Accuracy", "Precision", "Recall", "F1", "ROC_AUC")
cv_mean <- aggregate(cv_table[metric_cols], list(Model = cv_table$Model),
                     function(x) if (all(is.na(x))) NA_real_ else mean(x, na.rm = TRUE))
cv_mean <- cv_mean[order(-replace(cv_mean$F1, is.na(cv_mean$F1), -1),
                         -replace(cv_mean$ROC_AUC, is.na(cv_mean$ROC_AUC), -1)), ]
write.csv(cv_mean, file.path(out_dir, "cross_validation_model_comparison.csv"), row.names = FALSE)
print(cv_mean)
# Majority-class baseline: always predict Parkinson's
cv_baseline <- mean(train_subjects$status == "Parkinsons")
cat("Majority-class baseline accuracy (training subjects):", round(cv_baseline, 3), "\n")
if (length(glm_warnings)) {
  glm_warn_table <- unique(do.call(rbind, glm_warnings))
  write.csv(glm_warn_table, file.path(out_dir, "logistic_fit_warnings.csv"), row.names = FALSE)
  cat("Logistic fit warnings recorded (see logistic_fit_warnings.csv):\n"); print(glm_warn_table)
}

# =====================================================================
# 6. HOLDOUT MODEL EVALUATION
# =====================================================================
# For final model selection, use cross-validation only; do not choose using test scores.
selected_model <- as.character(cv_mean$Model[1])
cat("Model selected by training CV mean F1:", selected_model, "\n")
test_results <- list()
for (method in methods) {
  pred <- fit_predict(train, test, method)
  subject_pred <- to_subject(test, pred$prob)
  metrics <- data.frame(Model = method, score_subjects(subject_pred))
  test_results[[method]] <- metrics
  write.csv(subject_pred, file.path(out_dir, paste0("test_predictions_", method, ".csv")), row.names = FALSE)
}
test_table <- do.call(rbind, test_results)
write.csv(test_table, file.path(out_dir, "holdout_test_metrics.csv"), row.names = FALSE)
print(test_table)
holdout_baseline <- mean(unique(test[c("subject", "status")])$status == "Parkinsons")
cat("Majority-class baseline accuracy (holdout subjects):", round(holdout_baseline, 3),
    "- a model that labels everyone Parkinson's scores this.\n")

# =====================================================================
# 6B. SENSITIVITY ANALYSIS: DECISION THRESHOLD CHOSEN IN TRAINING CV
# =====================================================================
# The 0.5 cutoff ignores class imbalance (~76% Parkinson's subjects). Here the cutoff
# is chosen from out-of-fold TRAINING predictions only (maximise Youden J =
# sensitivity + specificity - 1), then applied unchanged to the holdout.
# This is supplementary; the primary model choice above is unchanged.
oof_df <- do.call(rbind, oof)
write.csv(oof_df, file.path(out_dir, "cv_out_of_fold_subject_predictions.csv"), row.names = FALSE)
pick_threshold <- function(d) {
  cand <- sort(unique(c(0.5, d$prob)))
  j <- sapply(cand, function(t) {
    pred <- d$prob >= t
    mean(pred[d$status == "Parkinsons"]) + mean(!pred[d$status == "Healthy"]) - 1
  })
  cand[which.max(j)]
}
thr_results <- list()
for (method in methods) {
  thr <- pick_threshold(oof_df[oof_df$Model == method, ])
  subject_pred <- read.csv(file.path(out_dir, paste0("test_predictions_", method, ".csv")))
  subject_pred$status <- factor(subject_pred$status, levels = c("Healthy", "Parkinsons"))
  s <- score_subjects(transform(subject_pred, prob = ifelse(prob >= thr, 1, 0)))
  thr_results[[method]] <- data.frame(Model = method, CV_threshold = round(thr, 3),
                                      s[c("Accuracy", "Recall", "TP", "TN", "FP", "FN")],
                                      Specificity = s$TN / (s$TN + s$FP))
}
thr_table <- do.call(rbind, thr_results)
write.csv(thr_table, file.path(out_dir, "holdout_metrics_cv_threshold.csv"), row.names = FALSE)
print(thr_table)

# =====================================================================
# 7. REPORT FIGURES AND FEATURE INTERPRETATION
# =====================================================================
plot_model <- function() {
  x <- cv_mean$F1; x[!is.finite(x)] <- 0
  # rev() so the best model is drawn at the top of the horizontal bar chart
  barplot(rev(x), names.arg=rev(cv_mean$Model), horiz=TRUE, las=1, col="steelblue",
          xlim=c(0,1), main="Grouped CV: mean subject-level F1", xlab="F1")
}
chosen <- read.csv(file.path(out_dir, paste0("test_predictions_", selected_model, ".csv")))
chosen$status <- factor(chosen$status, levels = c("Healthy", "Parkinsons"))
chosen$predicted <- factor(ifelse(chosen$prob >= 0.5, "Parkinsons", "Healthy"),
                           levels = c("Healthy", "Parkinsons"))
cm <- table(Actual = chosen$status, Predicted = chosen$predicted)
plot_cm <- function() {
  image(1:2, 1:2, t(cm[2:1,,drop=FALSE]), col=heat.colors(20), axes=FALSE,
        main=paste("Subject-level confusion matrix:", selected_model),
        xlab="Predicted", ylab="Actual")
  axis(1, 1:2, colnames(cm)); axis(2, 1:2, rev(rownames(cm)))
  for (i in 1:2) for (j in 1:2) text(j, 3-i, cm[i,j], cex=1.7)
}
roc_obj <- NULL
if (length(unique(chosen$status)) == 2) {
  roc_obj <- pROC::roc(chosen$status, chosen$prob,
                       levels=c("Healthy","Parkinsons"), direction="<", quiet=TRUE)
}
plot_roc <- function() {
  if (is.null(roc_obj)) { plot.new(); title("ROC unavailable: one class in holdout") }
  else { plot(roc_obj, main=paste("Holdout subject ROC:", selected_model)); abline(0,1,lty=2) }
}
processed <- prepare_features(train, train, feature_names, "Logistic")
train_y <- as.integer(train$status == "Parkinsons")
importance <- sapply(processed$train, function(x) suppressWarnings(abs(cor(x, train_y))))
importance[!is.finite(importance)] <- 0
imp_df <- data.frame(Feature=names(importance), AbsoluteCorrelation=as.numeric(importance))
imp_df <- imp_df[order(-imp_df$AbsoluteCorrelation),]
write.csv(imp_df, file.path(out_dir,"training_feature_ranking.csv"), row.names=FALSE)
plot_importance <- function() {
  top <- head(imp_df, 10)
  barplot(rev(top$AbsoluteCorrelation), names.arg=rev(top$Feature), horiz=TRUE,
          las=1, col="steelblue", main="Top voice features: association", xlab="Absolute correlation")
}
pca_data <- prepare_features(train, test, feature_names, "Logistic_PCA")
train_pc <- data.frame(pca_data$train[,1:2,drop=FALSE], status=train$status)
plot_pca <- function() {
  plot(train_pc$PC1,train_pc$PC2, pch=19,
       col=ifelse(train_pc$status=="Parkinsons","salmon3","skyblue3"),
       xlab="PC1",ylab="PC2", main="PCA of training recordings")
  legend("topright", c("Healthy", "Parkinsons"), pch=19,
         col=c("skyblue3", "salmon3"), bty="n")
}
save_png("05_model_comparison.png", plot_model, 1200,850)
save_png("06_subject_confusion_matrix.png", plot_cm)
save_png("07_subject_roc_curve.png", plot_roc)
save_png("08_feature_ranking.png", plot_importance, 1300,850)
save_png("09_pca_training.png", plot_pca)
writeLines(c("ASDS 6303 Parkinsons analysis", "Patient-level split and grouped CV",
             "Subject-level predictions average recordings for each patient",
             "Few independent subjects: estimates are uncertain",
             "Holdout accuracy should be compared with the majority-class baseline",
             "Section 6B: decision threshold chosen from training CV (supplementary)",
             "Model is not clinically validated"), file.path(out_dir,"README_results.txt"))

# ===============================
# 8. FINAL SUMMARY
# ===============================
cat("\nANALYSIS COMPLETE\n")
cat("Selected model (training grouped CV):", selected_model, "\n")
cat("Output folder:", normalizePath(out_dir), "\n")
print(cv_mean)
print(test_table)

#======================================END OF SCRIPT===========================================#