# Підключення бібліотек для візуалізації та обробки даних
library(ggplot2)
library(dplyr)

# Фіксуємо seed для відтворюваності результатів
set.seed(42)

# Створення середовища GridWorld 5x5
# n — розмір сітки, holes — координати ям, goal — координата цілі
make_gridworld <- function(n=5L, holes=list(c(2,2), c(1,3)), goal=c(4,4)) {
  env <- list()
  env$n <- n
  env$holes <- holes
  env$goal <- goal
  env$state <- c(0,0)
  
  # Функція кроку: отримує дію (1=вгору, 2=вниз, 3=вліво, 4=вправо)
  # повертає новий стан, винагороду і ознаку завершення епізоду
  env$step <- function(action) {
    s <- env$state; s_new <- s
    if (action==1) s_new[2] <- s_new[2]+1
    if (action==2) s_new[2] <- s_new[2]-1
    if (action==3) s_new[1] <- s_new[1]-1
    if (action==4) s_new[1] <- s_new[1]+1
    # якщо агент виходить за межі — залишається на місці
    if (any(s_new<0) || any(s_new>=(env$n))) s_new <- s
    env$state <<- s_new
    r <- -0.01; done <- FALSE
    # перевірка чи агент потрапив у яму — штраф -1 і кінець епізоду
    for (h in env$holes) if (all(s_new==h)) { r <- -1; done <- TRUE }
    # перевірка чи агент досяг цілі — винагорода +1 і кінець епізоду
    if (all(s_new==env$goal)) { r <- 1; done <- TRUE }
    list(state=s_new, reward=r, done=done)
  }
  
  # Функція скидання середовища — повертає агента на старт (0,0)
  env$reset <- function() { env$state <<- c(0,0); env$state }
  env
}

# Перетворення координат стану (x,y) в індекс рядка Q-таблиці (1..25)
S_to_i <- function(s, n=5L) s[1] + s[2]*n + 1L

# Кількість станів і дій
nS <- 25L
nA <- 4L

# Функція Q-learning з фіксованим початковим epsilon
# env — середовище, eps_fixed — початкове значення epsilon,
# alpha — швидкість навчання, gamma — коефіцієнт дисконтування,
# eps_decay — коефіцієнт зменшення epsilon після кожного епізоду
qlearn_eps <- function(env, eps_fixed, episodes=1000,
                       alpha=0.2, gamma=0.99, eps_decay=0.995){
  # Ініціалізація Q-таблиці нулями: рядки — стани, стовпці — дії
  Q       <- matrix(0, nrow=nS, ncol=nA)
  rewards <- numeric(episodes)
  eps     <- eps_fixed
  
  for (ep in 1:episodes){
    # Скидання середовища на початку кожного епізоду
    s    <- env$reset()
    done <- FALSE; G <- 0; steps <- 0
    
    while(!done && steps < 200){
      si <- S_to_i(s)
      
      # Epsilon-greedy вибір дії:
      # з ймовірністю eps — випадкова дія (дослідження)
      # з ймовірністю 1-eps — найкраща відома дія (експлуатація)
      a  <- if (runif(1) < eps) sample(1:nA, 1) else which.max(Q[si,])
      
      # Виконуємо дію і отримуємо перехід
      tr <- env$step(a)
      s2 <- tr$state; r <- tr$reward; done <- tr$done
      si2 <- S_to_i(s2)
      
      # TD-оновлення Q-значення за формулою Беллмана:
      # Q(s,a) <- Q(s,a) + alpha * (r + gamma*max_a'Q(s',a') - Q(s,a))
      td  <- r + gamma*max(Q[si2,]) - Q[si,a]
      Q[si,a] <- Q[si,a] + alpha*td
      
      s <- s2; G <- G + r; steps <- steps + 1
    }
    
    # Зберігаємо сумарну винагороду епізоду
    rewards[ep] <- G
    
    # Зменшуємо epsilon після кожного епізоду — агент поступово
    # переходить від дослідження до експлуатації; мінімум 0.01
    eps <- max(0.01, eps*eps_decay)
  }
  list(Q=Q, rewards=rewards)
}

# Три незалежні запуски Q-learning з різними початковими epsilon
# lapply застосовує qlearn_eps для кожного значення epsilon
epsilons <- c(0.05, 0.2, 0.4)
env      <- make_gridworld()
results  <- lapply(epsilons, function(e) qlearn_eps(env, eps_fixed=e))

# Функція ковзного середнього з вікном w епізодів
# stats::filter — симетричний фільтр, sides=2 — двостороннє вікно
# na.omit пізніше прибирає краї де вікно виходить за межі даних
rolling_mean <- function(x, w=50){
  stats::filter(x, rep(1/w, w), sides=2) |> as.numeric()
}

# Формуємо датафрейм для побудови графіку:
# для кожного epsilon згладжуємо криву і додаємо мітку epsilon як фактор
df_plot <- do.call(rbind, lapply(seq_along(epsilons), function(i){
  r        <- results[[i]]$rewards
  r_smooth <- rolling_mean(r, w=50)
  data.frame(
    ep      = 1:length(r),
    reward  = r_smooth,
    epsilon = factor(epsilons[i])
  )
})) |> na.omit()

# Будуємо графік порівняння трьох кривих навчання
# кожна крива — окремий колір відповідно до значення epsilon
p_sweep <- ggplot(df_plot, aes(x=ep, y=reward, color=epsilon)) +
  geom_line(linewidth=0.8) +
  scale_color_manual(
    values = c("0.05"="#E69F00", "0.2"="#0072B2", "0.4"="#009E73"),
    name   = "ε"
  ) +
  labs(
    title    = "Вплив ε на збіжність Q-learning",
    subtitle = "Ковзне середнє (вікно = 50 епізодів)",
    x        = "Епізод",
    y        = "Return"
  ) +
  theme_minimal(base_size=13) +
  theme(legend.position="bottom")

# Зберігаємо графік у файл
ggsave("lab5ind_epsilon_sweep.png", p_sweep, width=8, height=5, dpi=200)

# Обчислюємо метрики якості для останніх 100 епізодів кожного запуску:
# mean_return — середнє повернення (якість навченої політики)
# var_return  — дисперсія (нестабільність)
# sd_return   — стандартне відхилення (розкид результатів)
df_metrics <- do.call(rbind, lapply(seq_along(epsilons), function(i){
  last100 <- tail(results[[i]]$rewards, 100)
  data.frame(
    epsilon     = epsilons[i],
    mean_return = round(mean(last100), 4),
    var_return  = round(var(last100),  4),
    sd_return   = round(sd(last100),   4)
  )
}))

# Виводимо таблицю метрик у консоль
cat("\nМетрики останніх 100 епізодів\n")
print(df_metrics)