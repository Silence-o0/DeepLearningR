library(torch)
library(torchvision)
library(ggplot2)

set.seed(42)
torch_manual_seed(42)

device <- if (cuda_is_available()) "cuda" else "cpu"
cat("Device:", device, "\n")

# Завантаження даних MNIST
# torchvision надає готовий датасет MNIST з автоматичним завантаженням
# transform нормалізує пікселі з [0,255] до [-1,1]
train_ds <- mnist_dataset(
  root       = "data/",
  train      = TRUE,
  download   = TRUE,
  transform  = transform_to_tensor
)

test_ds <- mnist_dataset(
  root       = "data/",
  train      = FALSE,
  download   = TRUE,
  transform  = transform_to_tensor
)

# DataLoader розбиває датасет на батчі і перемішує дані
train_dl <- dataloader(train_ds, batch_size=64L, shuffle=TRUE)
test_dl  <- dataloader(test_ds,  batch_size=256L, shuffle=FALSE)

cat("Train samples:", length(train_ds), "\n")
cat("Test samples:", length(test_ds), "\n")

# CNN архітектура
# Два згорткових блоки + повнозв'язний класифікатор
# Вхід: (batch, 1, 28, 28) — одноканальне зображення 28x28
cnn_net <- nn_module(
  initialize = function(){
    self$conv1 <- nn_conv2d(1, 16, kernel_size=3, padding=1)
    self$conv2 <- nn_conv2d(16, 32, kernel_size=3, padding=1)
    self$fc1   <- nn_linear(32*7*7, 128)
    self$fc2   <- nn_linear(128, 10)
    self$pool  <- nn_max_pool2d(2)
    self$drop  <- nn_dropout(0.3)
  },
  forward = function(x){
    # додаємо вимір каналу: (batch,28,28) -> (batch,1,28,28)
    x <- x$unsqueeze(2)
    x <- x |> self$conv1() |> nnf_relu() |> self$pool()
    x <- x |> self$conv2() |> nnf_relu() |> self$pool()
    x <- x$view(c(-1L, 32L*7L*7L))
    x <- x |> self$fc1() |> nnf_relu() |> self$drop()
    x |> self$fc2()
  }
)

# MLP архітектура
# Простий повнозв'язний класифікатор на сирих пікселях
# Вхід: (batch, 784) — розгорнуте зображення 28x28
mlp_net <- nn_module(
  initialize = function(){
    self$fc1  <- nn_linear(784, 256)
    self$fc2  <- nn_linear(256, 128)
    self$fc3  <- nn_linear(128, 10)
    self$drop <- nn_dropout(0.3)
  },
  forward = function(x){
    # (batch,28,28) -> (batch,784)
    x <- x$view(c(-1L, 784L))
    x <- x |> self$fc1() |> nnf_relu() |> self$drop()
    x <- x |> self$fc2() |> nnf_relu() |> self$drop()
    x |> self$fc3()
  }
)

# Функція навчання
train_model <- function(model, train_dl, epochs=5, lr=1e-3, name="model"){
  model <- model$to(device=device)
  optimizer <- optim_adam(model$parameters, lr=lr)
  history   <- numeric(epochs)
  
  for (epoch in 1:epochs){
    model$train()
    total_loss <- 0; n_batches <- 0
    
    coro::loop(for (batch in train_dl){
      x <- batch[[1]]$to(device=device)
      y <- batch[[2]]$to(device=device)
      
      optimizer$zero_grad()
      logits <- model(x)
      # крос-ентропійна втрата для багатокласової класифікації
      loss   <- nnf_cross_entropy(logits, y)
      loss$backward()
      optimizer$step()
      
      total_loss <- total_loss + loss$item()
      n_batches  <- n_batches + 1
    })
    
    avg_loss <- total_loss / n_batches
    history[epoch] <- avg_loss
    cat(sprintf("%s | Epoch %d/%d | Loss: %.4f\n", name, epoch, epochs, avg_loss))
  }
  list(model=model, history=history)
}

# Функція оцінки одної моделі
evaluate_model <- function(model, test_dl){
  model$eval()
  correct <- 0; total <- 0
  
  with_no_grad({
    coro::loop(for (batch in test_dl){
      x <- batch[[1]]$to(device=device)
      y <- batch[[2]]$to(device=device)
      logits <- model(x)
      preds  <- logits$argmax(dim=2)
      correct <- correct + (preds == y)$sum()$item()
      total   <- total + y$size(1)
    })
  })
  correct / total
}

# Функція soft voting
# Усереднюємо ймовірності (softmax) двох моделей
# і беремо клас з найвищою усередненою ймовірністю
evaluate_ensemble <- function(cnn, mlp, test_dl){
  cnn$eval(); mlp$eval()
  correct <- 0; total <- 0
  
  with_no_grad({
    coro::loop(for (batch in test_dl){
      x <- batch[[1]]$to(device=device)
      y <- batch[[2]]$to(device=device)
      
      # ймовірності кожної моделі через softmax
      probs_cnn <- nnf_softmax(cnn(x), dim=2)
      probs_mlp <- nnf_softmax(mlp(x), dim=2)
      
      # soft voting: середня ймовірність по двох моделях
      probs_avg <- (probs_cnn + probs_mlp) / 2
      preds     <- probs_avg$argmax(dim=2)
      
      correct <- correct + (preds == y)$sum()$item()
      total   <- total + y$size(1)
    })
  })
  correct / total
}

# Навчання моделей
cat("\nНавчання CNN...\n")
cnn_result <- train_model(cnn_net(), train_dl, epochs=5, lr=1e-3, name="CNN")

cat("\nНавчання MLP...\n")
mlp_result <- train_model(mlp_net(), train_dl, epochs=5, lr=1e-3, name="MLP")

cnn_model <- cnn_result$model
mlp_model <- mlp_result$model

# Оцінка
acc_cnn      <- evaluate_model(cnn_model, test_dl)
acc_mlp      <- evaluate_model(mlp_model, test_dl)
acc_ensemble <- evaluate_ensemble(cnn_model, mlp_model, test_dl)

cat(sprintf("\nAccuracy CNN:      %.4f (%.2f%%)\n", acc_cnn,      acc_cnn*100))
cat(sprintf("Accuracy MLP:      %.4f (%.2f%%)\n", acc_mlp,      acc_mlp*100))
cat(sprintf("Accuracy Ensemble: %.4f (%.2f%%)\n", acc_ensemble, acc_ensemble*100))
cat(sprintf("Виграш Ensemble vs CNN: %+.2f%%\n", (acc_ensemble - acc_cnn)*100))
cat(sprintf("Виграш Ensemble vs MLP: %+.2f%%\n", (acc_ensemble - acc_mlp)*100))

# Візуалізація кривих навчання
df_history <- data.frame(
  epoch = rep(1:5, 2),
  loss  = c(cnn_result$history, mlp_result$history),
  model = rep(c("CNN", "MLP"), each=5)
)

p_loss <- ggplot(df_history, aes(x=epoch, y=loss, color=model)) +
  geom_line(linewidth=1) +
  geom_point(size=2) +
  scale_color_manual(values=c("CNN"="#0072B2", "MLP"="#E69F00")) +
  labs(title="Криві навчання CNN та MLP",
       x="Епоха", y="Loss (Cross-Entropy)") +
  theme_minimal(base_size=13)
ggsave("lab6_loss_curves.png", p_loss, width=7, height=4, dpi=200)

# Порівняльний барплот точності
df_acc <- data.frame(
  model    = c("CNN", "MLP", "Ensemble\n(Soft Voting)"),
  accuracy = c(acc_cnn, acc_mlp, acc_ensemble)
)

p_acc <- ggplot(df_acc, aes(x=model, y=accuracy, fill=model)) +
  geom_col(width=0.5, alpha=0.85) +
  geom_text(aes(label=sprintf("%.2f%%", accuracy*100)),
            vjust=-0.5, size=4.5) +
  scale_fill_manual(values=c("CNN"="#0072B2", "MLP"="#E69F00",
                             "Ensemble\n(Soft Voting)"="#009E73")) +
  scale_y_continuous(limits=c(0, 1), labels=scales::percent) +
  labs(title="Порівняння точності: CNN vs MLP vs Ensemble",
       x=NULL, y="Accuracy") +
  theme_minimal(base_size=13) +
  theme(legend.position="none")
ggsave("lab6_accuracy.png", p_acc, width=6, height=5, dpi=200)