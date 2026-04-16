# Підключення бібліотеки reticulate для інтеграції R з Python
library(reticulate)

# Активація віртуального середовища з встановленими залежностями
venv_path <- file.path(Sys.getenv("USERPROFILE"), ".venvs", "duffusers")
use_virtualenv(venv_path, required = TRUE)

# Імпорт необхідних Python-бібліотек
torch     <- import("torch")      # PyTorch для роботи з тензорами і пристроями
diffusers <- import("diffusers")  # бібліотека дифузійних моделей
PIL       <- import("PIL.Image")  # бібліотека для роботи із зображеннями

# Визначаємо пристрій: GPU якщо доступний, інакше CPU
device <- if (torch$cuda$is_available()) "cuda" else "cpu"

# Завантажуємо Stable Diffusion pipeline для генерації зображень з тексту
# float16 зменшує використання пам'яті вдвічі (актуально для GPU)
pipe <- diffusers$StableDiffusionPipeline$from_pretrained(
  "runwayml/stable-diffusion-v1-5",
  torch_dtype = torch$float16L
)$to(device)

# Встановлюємо планувальник EulerAncestral — стохастичний scheduler
# що дає деталізовані різноманітні результати за помірної кількості кроків
pipe$scheduler <- diffusers$EulerAncestralDiscreteScheduler$from_config(
  pipe$scheduler$config
)

# Фіксуємо промпт і негативний промпт для всіх чотирьох генерацій
# Це забезпечує чисте порівняння — змінюється лише guidance_scale
prompt  <- "a serene mountain lake at sunset, cinematic, volumetric light"
neg     <- "blurry, low quality, artifacts"

# Чотири значення guidance_scale для дослідження впливу CFG
# від слабкого (3) до сильного (12) слідування промпту
scales  <- c(3, 6, 9, 12)

# Список для збереження згенерованих зображень для подальшого колажу
images  <- list()

# Цикл генерації — для кожного значення guidance_scale окремий запуск
for (scale in scales) {
  # Фіксуємо однаковий seed для кожної генерації — всі зображення
  # стартують з ідентичного шуму, що дозволяє чисто порівняти вплив scale
  generator <- torch$Generator(device = device)$manual_seed(1234L)

  result <- pipe(
    prompt              = prompt,
    negative_prompt     = neg,
    num_inference_steps = as.integer(30), # 30 кроків — баланс якості і швидкості
    guidance_scale      = scale,          # змінний параметр експерименту
    generator           = generator
  )

  # Зберігаємо зображення в список для подальшого складання колажу
  img <- result$images[[1L]]
  images <- c(images, list(img))
  cat("guidance_scale =", scale, "done\n")
}

# Створення колажу 2x2
# Отримуємо розміри одного зображення (всі однакові — 512x512)
w <- images[[1]]$size[[1]]
h <- images[[1]]$size[[2]]

# Створюємо порожнє RGB зображення подвійної ширини і висоти
collage <- PIL$new("RGB", list(w*2L, h*2L))

# Розміщуємо чотири зображення на колажі:
# верхній лівий  — scale=3
# верхній правий — scale=6
# нижній лівий   — scale=9
# нижній правий  — scale=12
collage$paste(images[[1]], list(0L,  0L)) # верхній лівий
collage$paste(images[[2]], list(w,   0L)) # верхній правий
collage$paste(images[[3]], list(0L,  h))  # нижній лівий
collage$paste(images[[4]], list(w,   h))  # нижній правий

# Зберігаємо фінальний колаж
collage$save("Lab4/lab4ind_collage.png")