library(torch)
library(ggplot2)

# Фіксуємо випадковість для відтворюваності результатів
set.seed(42)
torch_manual_seed(42)

# Завантажуємо датасет iris
data(iris)

# Нормалізуємо числові ознаки (mean=0, std=1)
X <- as.matrix(scale(iris[, 1:4]))

# Перетворюємо класи у числа (1, 2, 3)
y <- as.integer(iris$Species)

# Кількість об'єктів
n <- nrow(X)

# Випадковим чином ділимо дані на train (80%) і test (20%)
idx  <- sample(1:n, round(0.8*n))
X_tr <- X[idx, ];  y_tr <- y[idx]
X_te <- X[-idx, ]; y_te <- y[-idx]

# Функція створення та навчання моделі
build_and_train <- function(drop_val, epochs=200, lr=0.01){
  
  # Конвертуємо train-дані у torch-тензори
  x_tr_t <- torch_tensor(X_tr, dtype=torch_float())
  y_tr_t <- torch_tensor(y_tr, dtype=torch_long())
  
  # Опис нейронної мережі
  model <- nn_module(
    initialize = function(){
      # Перший повнозв'язний шар: 4 -> 32
      self$fc1 <- nn_linear(4, 32)
      
      # Dropout після першого шару
      self$do1 <- nn_dropout(drop_val)
      
      # Другий шар: 32 -> 32
      self$fc2 <- nn_linear(32, 32)
      
      # Dropout після другого шару
      self$do2 <- nn_dropout(drop_val)
      
      # Вихідний шар: 32 -> 3 (кількість класів)
      self$out <- nn_linear(32, 3)
    },
    
    # Forward pass (як проходять дані через мережу)
    forward = function(x){
      x <- nnf_relu(self$fc1(x))  # лінійний шар + ReLU
      x <- self$do1(x)            # dropout
      x <- nnf_relu(self$fc2(x))  # другий шар + ReLU
      x <- self$do2(x)            # dropout
      self$out(x)                 # логіти (без softmax)
    }
  )()
  
  # Оптимізатор Adam
  opt <- optim_adam(model$parameters, lr=lr)
  
  # Цикл навчання
  for (e in 1:epochs){
    model$train()       # режим навчання (dropout активний)
    opt$zero_grad()     # обнулення градієнтів
    
    # Обчислюємо втрату (cross-entropy автоматично застосовує softmax)
    loss <- nnf_cross_entropy(model(x_tr_t), y_tr_t)
    
    loss$backward()     # зворотне поширення
    opt$step()          # оновлення ваг
  }
  
  # Переводимо модель у режим оцінки
  model$eval()
  model
}

# MC Dropout: багаторазовий прогноз з увімкненим dropout
mc_predict <- function(model, X_mat, T=50){
  
  n_obs  <- nrow(X_mat)
  
  # Матриця для накопичення ймовірностей
  result <- matrix(0, nrow=n_obs, ncol=3)
  
  # T разів проганяємо дані через модель
  for (t in 1:T){
    
    model$train()  # важливо: dropout має бути увімкнений
    
    x_t <- torch_tensor(X_mat, dtype=torch_float())
    
    with_no_grad({
      logits <- model(x_t)
      
      # Перетворюємо логіти у ймовірності через softmax
      probs_r <- matrix(
        as.numeric(nnf_softmax(logits, dim=2)),
        nrow=n_obs, ncol=3
      )
    })
    
    # Накопичуємо ймовірності
    result <- result + probs_r
  }
  
  # Усереднюємо по всіх проходах
  result / T
}

# Функція ентропії (міра невизначеності)
entropy <- function(prob_vec) -sum(prob_vec * log(prob_vec + 1e-12))

# Різні значення dropout
drop_rates <- seq(0.1, 0.6, by=0.1)

# Таблиця результатів
results <- data.frame(
  drop_rate   = numeric(),
  accuracy    = numeric(),
  uncertainty = numeric()
)

# Основний цикл експерименту
for (dr in drop_rates){
  
  cat(sprintf("Навчання: dropout=%.1f\n", dr))
  
  # Навчаємо модель з конкретним dropout
  model  <- build_and_train(dr)
  
  # Отримуємо усереднені ймовірності через MC Dropout
  p_mean <- mc_predict(model, X_te, T=50)
  
  # Передбачений клас — той, що має максимальну ймовірність
  y_hat  <- apply(p_mean, 1, which.max)
  
  # Accuracy
  acc <- mean(y_hat == y_te)
  
  # Середня ентропія (невизначеність)
  unc <- mean(apply(p_mean, 1, entropy))
  
  # Зберігаємо результат
  results <- rbind(results, data.frame(
    drop_rate   = dr,
    accuracy    = acc,
    uncertainty = unc
  ))
}

cat("\nРезультати\n")
print(results)

# Графік: dropout vs accuracy
p1 <- ggplot(results, aes(x=drop_rate, y=accuracy)) +
  geom_line(linewidth=1, color="#0072B2") +
  geom_point(size=3, color="#0072B2") +
  labs(title="Dropout rate vs Accuracy (MC-Dropout)",
       x="Dropout rate (p)", y="Accuracy") +
  theme_minimal(base_size=13)

ggsave("lab7_dropout_accuracy.png", p1, width=7, height=4, dpi=200)

# Графік: dropout vs uncertainty
p2 <- ggplot(results, aes(x=drop_rate, y=uncertainty)) +
  geom_line(linewidth=1, color="#E69F00") +
  geom_point(size=3, color="#E69F00") +
  labs(title="Dropout rate vs Uncertainty (Ентропія)",
       x="Dropout rate (p)", y="Середня ентропія") +
  theme_minimal(base_size=13)

ggsave("lab7_dropout_uncertainty.png", p2, width=7, height=4, dpi=200)

# Нормалізація значень для спільного графіка
df_combined <- data.frame(
  drop_rate = rep(results$drop_rate, 2),
  value     = c(
    # нормалізація accuracy у [0,1]
    (results$accuracy - min(results$accuracy)) /
      (max(results$accuracy) - min(results$accuracy) + 1e-9),
    
    # нормалізація uncertainty у [0,1]
    (results$uncertainty - min(results$uncertainty)) /
      (max(results$uncertainty) - min(results$uncertainty) + 1e-9)
  ),
  metric = rep(c("Accuracy", "Uncertainty"), each=nrow(results))
)

# Комбінований графік
p3 <- ggplot(df_combined, aes(x=drop_rate, y=value, color=metric)) +
  geom_line(linewidth=1) +
  geom_point(size=3) +
  scale_color_manual(values=c("Accuracy"="#0072B2", "Uncertainty"="#E69F00")) +
  labs(title="Dropout rate: Accuracy vs Uncertainty (нормалізовано)",
       x="Dropout rate (p)", y="Нормалізоване значення", color=NULL) +
  theme_minimal(base_size=13) +
  theme(legend.position="bottom")

ggsave("lab7_dropout_combined.png", p3, width=7, height=4, dpi=200)