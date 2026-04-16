# Підключення бібліотеки reticulate для інтеграції R з Python
library(reticulate)

# Шлях до віртуального середовища з встановленими Python-залежностями
venv_path <- file.path(Sys.getenv("USERPROFILE"), ".venvs", "diffusers")
# Активація віртуального середовища — всі подальші Python виклики використовують його
use_virtualenv(venv_path, required = TRUE)

# Імпорт Python-бібліотек через reticulate
np        <- import("numpy")       # числові операції
torch     <- import("torch")       # PyTorch — основа для роботи з тензорами і GPU
diffusers <- import("diffusers")   # бібліотека Hugging Face для дифузійних моделей

# Визначаємо пристрій для обчислень: GPU (cuda) якщо доступний, інакше CPU
device <- if (torch$cuda$is_available()) "cuda" else "cpu"

# 4.2 Text-to-Image
# Завантажуємо Stable Diffusion pipeline для генерації зображень з тексту
# from_pretrained завантажує ваги моделі з Hugging Face Hub (~4GB при першому запуску)
# torch_dtype=float16 зменшує використання пам'яті вдвічі (тільки для GPU)
pipe <- diffusers$StableDiffusionPipeline$from_pretrained(
  "runwayml/stable-diffusion-v1-5",
  torch_dtype = torch$float16L
)$to(device) # переносимо модель на обраний пристрій

# Замінюємо стандартний планувальник на EulerAncestral
# Цей scheduler стохастичний — додає випадковість на кожному кроці,
# що дає детальніші та різноманітніші результати
pipe$scheduler <- diffusers$EulerAncestralDiscreteScheduler$from_config(
  pipe$scheduler$config
)

# Фіксуємо seed для відтворюваності — при однаковому seed результат завжди однаковий
generator <- torch$Generator(device = device)$manual_seed(1234L)

# Запускаємо генерацію зображення з тексту
# prompt — текстовий опис бажаного зображення
# negative_prompt — що модель має уникати
# num_inference_steps — кількість кроків зворотної дифузії (більше = краща якість)
# guidance_scale — сила відповідності промпту (7.5 = оптимальний баланс)
result <- pipe(
  prompt              = "a serene forest path in autumn, golden light through trees, ultra-detailed",
  negative_prompt     = "blurry, low quality, artifacts",
  num_inference_steps = as.integer(30),
  guidance_scale      = 7.5,
  generator           = generator
)
# Зберігаємо перше (і єдине) згенероване зображення
result$images[[1L]]$save("lab4_t2i_nature.png")

# 4.3 Image-to-Image
# Завантажуємо pipeline для стилізації існуючого зображення
# Відрізняється від t2i тим що приймає вхідне зображення як основу
pipe_i2i <- diffusers$StableDiffusionImg2ImgPipeline$from_pretrained(
  "runwayml/stable-diffusion-v1-5",
  torch_dtype = torch$float16L
)$to(device)

# Відкриваємо вхідне зображення через PIL і конвертуємо в RGB
# (jfif може містити EXIF дані які треба прибрати через convert)
init_image <- import("PIL.Image")$open("Lab4/image.jfif")$convert("RGB")

# Генеруємо стилізовану версію вхідного зображення
# strength=0.6 — модель змінює 60% зображення і зберігає 40% структури оригіналу
# при strength=1.0 результат не залежав би від вхідного зображення взагалі
result2 <- pipe_i2i(
  prompt              = "oil painting of a nature scene, vivid colors, impressionist style",
  image               = init_image,
  strength            = 0.6,
  guidance_scale      = 8.0,
  num_inference_steps = as.integer(35)
)
result2$images[[1L]]$save("lab4_i2i_nature.png")

# 4.4 Inpainting
# Завантажуємо спеціальну модель для inpainting — вона навчена окремо
# і оптимізована саме для відновлення замаскованих ділянок
pipe_inp <- diffusers$StableDiffusionInpaintPipeline$from_pretrained(
  "runwayml/stable-diffusion-inpainting",
  torch_dtype = torch$float16L
)$to(device)

# Завантажуємо вхідне зображення і маску
# Маска: білі пікселі = ділянки для заміни, чорні = залишити без змін
scene <- import("PIL.Image")$open("Lab4/image.jfif")$convert("RGB")
mask  <- import("PIL.Image")$open("Lab4/mask_image.png")$convert("RGB")

# Запускаємо inpainting — модель замінює білу область маски
# відповідно до промпту зберігаючи решту зображення незмінною
# 40 кроків для кращої якості відновлення деталей
res_inp <- pipe_inp(
  prompt              = "a blooming flower garden, realistic lighting, ultra-detailed",
  image               = scene,
  mask_image          = mask,
  num_inference_steps = as.integer(40),
  guidance_scale      = 7.0
)
res_inp$images[[1L]]$save("lab4_inpaint_nature.png")

# 4.5 Schedulers
# Створюємо список з трьох різних планувальників для порівняння
# EulerA — стохастичний, різноманітні результати
# DDIM — детермінований, стабільний результат
# DPMS2 — найшвидший, якісний результат за малої кількості кроків
schedulers <- list(
  "EulerA" = diffusers$EulerAncestralDiscreteScheduler,
  "DDIM"   = diffusers$DDIMScheduler,
  "DPMS2"  = diffusers$DPMSolverMultistepScheduler
)

# Для кожного планувальника замінюємо scheduler в існуючому pipeline
# from_config зберігає всі налаштування моделі, змінюючи лише алгоритм семплінгу
# Однаковий промпт дозволяє порівняти вплив scheduler на результат
for (name in names(schedulers)) {
  pipe$scheduler <- schedulers[[name]]$from_config(pipe$scheduler$config)
  out <- pipe(
    prompt              = "a serene mountain lake at sunset, cinematic, volumetric light",
    negative_prompt     = "lowres, bad anatomy, watermark",
    num_inference_steps = as.integer(25),
    guidance_scale      = 6.5
  )
  # Зберігаємо з назвою планувальника для зручного порівняння
  out$images[[1L]]$save(paste0("lab4_t2i_", name, ".png"))
}