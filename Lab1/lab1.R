# Перевірка та встановлення необхідних бібліотек
packages <- c("torch", "ggplot2", "caret", "reshape2")
for (pkg in packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg)
    library(pkg, character.only = TRUE)
  }
}

set.seed(42)
torch_manual_seed(42)

# Підготовка даних
data(iris)
# Нормалізація ознак (0-1)
normalize <- function(x) (x - min(x)) / (max(x) - min(x))
features <- as.matrix(sapply(iris[, 1:4], normalize))
# Мітки класів 0,1,2
labels <- as.integer(iris$Species) - 1L

# Розподіл на train/test (80/20)
idx <- sample(nrow(iris), 120)
X_train <- features[idx, ]
y_train <- labels[idx]
X_test  <- features[-idx, ]
y_test  <- labels[-idx]

# Перетворення у тензори для torch
X_train_t <- torch_tensor(X_train, dtype = torch_float())
y_train_t <- torch_tensor(y_train + 1L, dtype = torch_long())  # 1-based для nll_loss
X_test_t  <- torch_tensor(X_test,  dtype = torch_float())
y_test_t  <- torch_tensor(y_test  + 1L, dtype = torch_long())

# Побудова MLP (4->16->8->3)
mlp <- nn_module(
  initialize = function() {
    self$fc1 <- nn_linear(4, 16)   # перший шар
    self$fc2 <- nn_linear(16, 8)   # другий шар
    self$fc3 <- nn_linear(8, 3)    # вихідний шар
    self$relu <- nn_relu()          # функція активації
    self$dropout <- nn_dropout(p = 0.2)  # dropout для регуляризації
  },
  forward = function(x) {
    x <- self$relu(self$fc1(x))   # активація першого шару
    x <- self$dropout(x)          # випадкове відключення нейронів
    x <- self$relu(self$fc2(x))   # активація другого шару
    x <- self$fc3(x)              # вихідний шар
    nnf_log_softmax(x, dim = 2)   # логарифмована ймовірність
  }
)

model     <- mlp()
optimizer <- optim_adam(model$parameters, lr = 0.01)  # оптимізатор Adam

# Навчання моделі
EPOCHS <- 150
history <- data.frame(epoch = integer(EPOCHS),
                      loss = numeric(EPOCHS),
                      accuracy = numeric(EPOCHS))

for (epoch in seq_len(EPOCHS)) {
  model$train()              # включення режиму навчання
  optimizer$zero_grad()      # обнулення градієнтів
  
  output <- model(X_train_t)                 # передбачення
  loss   <- nnf_nll_loss(output, y_train_t) # обчислення втрати
  loss$backward()                           # обчислення градієнтів
  optimizer$step()                           # оновлення ваг
  
  # Обчислення точності на train
  preds   <- as.integer(output$argmax(dim = 2)$squeeze())
  correct <- sum(preds == as.integer(y_train_t))
  acc     <- correct / length(y_train)
  
  # Збереження історії
  history[epoch, ] <- list(epoch, loss$item(), acc)
  
  # Вивід прогресу
  if (epoch %% 25 == 0)
    cat(sprintf("Епоха %3d | Loss: %.4f | Acc: %.2f%%\n",
                epoch, loss$item(), acc * 100))
}

# Оцінка на тестовому наборі
model$eval()                 # режим оцінки
with_no_grad({
  test_out <- model(X_test_t)
  test_preds_idx <- as.integer(test_out$argmax(dim = 2)$squeeze())
})
test_acc <- sum(test_preds_idx == as.integer(y_test_t)) / length(y_test)
cat(sprintf("\nТочність на тестовому наборі: %.2f%%\n", test_acc * 100))

# Графік втрат
p_loss <- ggplot(history, aes(x = epoch, y = loss)) +
  geom_line(colour = "#E74C3C", linewidth = 1) +
  labs(title = "Втрати під час навчання", x = "Епоха", y = "NLL Loss") +
  theme_minimal(base_size = 13)

# Графік точності
p_acc <- ggplot(history, aes(x = epoch, y = accuracy * 100)) +
  geom_line(colour = "#2ECC71", linewidth = 1) +
  geom_hline(yintercept = 90, linetype = "dashed", colour = "grey50") +
  labs(title = "Точність під час навчання", x = "Епоха", y = "Точність (%)") +
  theme_minimal(base_size = 13)

print(p_loss)
print(p_acc)

# Матриця плутанини
species_names <- levels(iris$Species)
pred_labels <- factor(species_names[test_preds_idx], levels = species_names)
true_labels <- factor(species_names[y_test + 1L], levels = species_names)

cm <- confusionMatrix(pred_labels, true_labels)
print(cm)

# Візуалізація матриці плутанини
cm_df <- as.data.frame(cm$table)
colnames(cm_df) <- c("Прогноз", "Справжній", "Freq")

p_cm <- ggplot(cm_df, aes(x = Справжній, y = Прогноз, fill = Freq)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = Freq), size = 6, fontface = "bold") +
  scale_fill_gradient(low = "#EBF5FB", high = "#2471A3") +
  labs(title = "Матриця помилок — тестовий набір",
       x = "Справжній клас", y = "Прогнозований клас") +
  theme_minimal(base_size = 13)

print(p_cm)

