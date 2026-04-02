# Імпортуємо необхідні бібліотеки
library(keras)
library(tensorflow)
library(ggplot2)
library(dplyr)

# Встановлюємо фіксований seed для генератора випадкових чисел у R
# Це потрібно для того, щоб результати були відтворювані при кожному запуску
set.seed(42)
# Встановлюємо seed для TensorFlow, щоб навчання нейромережі також було відтворюваним
tensorflow::tf$random$set_seed(42L)

# 1. Завантаження та підготовка даних

# dataset_fashion_mnist() завантажує зображення одягу (28x28 px, 10 класів)
mnist <- dataset_fashion_mnist()

# Розподіляємо дані на навчальні та тестові
c(x_train, y_train) %<-% mnist$train
c(x_test,  y_test)  %<-% mnist$test

# Масштабуємо пікселі з діапазону 0–255 до 0–1
# Це допомагає нейромережі швидше і стабільніше навчатись
x_train <- array_reshape(x_train / 255, c(nrow(x_train), 28, 28, 1))
x_test  <- array_reshape(x_test  / 255, c(nrow(x_test), 28, 28, 1))

# Задаємо форму входу для першого згорткового шару
input_shape <- c(28, 28, 1)  # висота, ширина, кількість каналів
num_classes <- 10L           # 10 класів одягу

# 2. Функція для створення CNN з параметром kernel — розмір ядра згортки

build_cnn <- function(kernel) {
  keras_model_sequential() |>
    # Перший згортковий шар: 32 фільтри, ядро kernel×kernel
    # padding = "same" означає, що розміри вихідної карти ознак будуть такі ж, як у входу
    layer_conv_2d(32, kernel_size = kernel, activation = "relu",
                  input_shape = input_shape, padding = "same") |>
    # Batch Normalization нормалізує вихід згортки, допомагає швидше навчатися
    layer_batch_normalization() |>
    # Другий згортковий шар з таким же ядром і активацією ReLU
    layer_conv_2d(32, kernel_size = kernel, activation = "relu",
                  padding = "same") |>
    # Max Pooling зменшує розміри карти ознак вдвічі, зберігаючи найбільш виразні ознаки
    layer_max_pooling_2d(pool_size = 2) |>
    # Dropout випадково відключає 25% нейронів для запобігання перенавчанню
    layer_dropout(0.25) |>
    # Збільшуємо кількість фільтрів до 64 для глибшого навчання
    layer_conv_2d(64, kernel_size = kernel, activation = "relu",
                  padding = "same") |>
    layer_batch_normalization() |>
    layer_conv_2d(64, kernel_size = kernel, activation = "relu",
                  padding = "same") |>
    layer_max_pooling_2d(pool_size = 2) |>
    layer_dropout(0.25) |>
    # Перетворюємо 2D карти ознак у 1D вектор для повнозв'язного шару
    layer_flatten() |>
    # Повнозв'язний шар з 128 нейронами та ReLU активацією
    layer_dense(128, activation = "relu") |>
    # Dropout для повнозв'язного шару, відключає 50% нейронів
    layer_dropout(0.5) |>
    # Вихідний шар з 10 нейронами (по одному на клас) та softmax для ймовірностей
    layer_dense(num_classes, activation = "softmax")
}

# Створюємо дві моделі з різними ядрами для порівняння
model_3x3 <- build_cnn(kernel = 3)
model_5x5 <- build_cnn(kernel = 5)

# 3. Перевірка кількості параметрів у моделях

# Виводимо структуру моделі та кількість параметрів
summary(model_3x3)
summary(model_5x5)

# Обчислюємо сумарну кількість тренованих параметрів для порівняння
params_3x3 <- sum(sapply(model_3x3$trainable_variables, function(v) prod(v$shape$as_list())))
params_5x5 <- sum(sapply(model_5x5$trainable_variables, function(v) prod(v$shape$as_list())))
cat(sprintf("Тренованих параметрів: 3×3 = %s | 5×5 = %s\n",
            format(params_3x3, big.mark = ","),
            format(params_5x5, big.mark = ",")))

# 4. Компіляція моделей

compile_model <- function(m) {
  m |> compile(
    # Використовуємо sparse_categorical_crossentropy, оскільки мітки представлені числами
    loss      = "sparse_categorical_crossentropy",
    # Оптимізатор Adam з learning_rate = 0.001
    optimizer = optimizer_adam(learning_rate = 1e-3),
    # Метрика, яку відстежуємо під час навчання — точність
    metrics   = "accuracy"
  )
}

model_3x3 <- compile_model(model_3x3)
model_5x5 <- compile_model(model_5x5)

# 5. Колбеки для навчання

make_callbacks <- function() list(
  # EarlyStopping зупиняє навчання, якщо val_loss не покращується 5 епох поспіль
  callback_early_stopping(monitor = "val_loss", patience = 5,
                          restore_best_weights = TRUE),
  # Зменшує learning rate, якщо val_loss не покращується 2 епохи
  callback_reduce_lr_on_plateau(monitor = "val_loss", factor = 0.5,
                                patience = 2, min_lr = 1e-6)
)

# 6. Навчання моделей

cat("Навчання CNN 3×3...\n")
hist_3x3 <- model_3x3 |>
  fit(x_train, y_train,
      validation_split = 0.2,   # 20% даних використовуються для валідації
      epochs = 20, batch_size = 128,
      callbacks = make_callbacks(), verbose = 2)

cat("Навчання CNN 5×5...\n")
hist_5x5 <- model_5x5 |>
  fit(x_train, y_train,
      validation_split = 0.2,
      epochs = 20, batch_size = 128,
      callbacks = make_callbacks(), verbose = 2)

# 7. Оцінка моделей на тестовому наборі

res_3x3 <- model_3x3 |> evaluate(x_test, y_test, verbose = 0)
res_5x5 <- model_5x5 |> evaluate(x_test, y_test, verbose = 0)

# Виводимо точність на тестовому наборі
cat(sprintf("Test Accuracy → 3×3: %.2f%%  |  5×5: %.2f%%\n",
            res_3x3["accuracy"] * 100,
            res_5x5["accuracy"] * 100))

# 8. Побудова графіка точності на валідації

n3 <- length(hist_3x3$metrics$val_accuracy)  # Кількість епох для 3×3
n5 <- length(hist_5x5$metrics$val_accuracy)  # Кількість епох для 5×5

# Створюємо один датафрейм для обох моделей для ggplot
df_plot <- bind_rows(
  data.frame(
    epoch    = seq_len(n3),
    val_acc  = hist_3x3$metrics$val_accuracy,
    model    = "CNN 3×3"
  ),
  data.frame(
    epoch    = seq_len(n5),
    val_acc  = hist_5x5$metrics$val_accuracy,
    model    = "CNN 5×5"
  )
)

# Графік лінії точності на валідації по епохах
p_val_acc <- ggplot(df_plot, aes(x = epoch, y = val_acc * 100, colour = model)) +
  geom_line(linewidth = 1.1) +          # Лінія точності
  geom_point(size = 1.5, alpha = 0.7) + # Крапки для кожної епохи
  scale_colour_manual(values = c("CNN 3×3" = "#2471A3",
                                 "CNN 5×5" = "#E74C3C")) +
  labs(
    title   = "Validation Accuracy: 3×3 vs 5×5 ядра",
    x       = "Епоха",
    y       = "Точність на валідації (%)",
    colour  = "Модель"
  ) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "bottom")

print(p_val_acc)

# 9. Підсумкова таблиця для порівняння моделей

summary_df <- data.frame(
  Модель         = c("CNN 3×3", "CNN 5×5"),
  Параметри      = c(params_3x3, params_5x5),                  # Кількість тренованих параметрів
  Епох_навчання  = c(n3, n5),                                 # Кількість епох навчання
  Test_Accuracy  = c(round(res_3x3["accuracy"] * 100, 2),     # Точність на тесті
                     round(res_5x5["accuracy"] * 100, 2))
)
print(summary_df)