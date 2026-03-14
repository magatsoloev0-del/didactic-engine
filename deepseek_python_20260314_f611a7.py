import os
import logging
from datetime import datetime
from io import BytesIO

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# Загрузка переменных окружения
load_dotenv()
TG_TOKEN = os.getenv("TG_BOT_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Настройка логирования
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

# Хранилище данных пользователей (в оперативной памяти)
# Структура: user_data[user_id] = {
#     'goal': int,
#     'entries': list[dict],  # каждый приём пищи: {'timestamp': datetime, 'calories': int, 'description': str, 'photo_id': str}
#     'pending_entry': dict | None  # временные данные для ручного ввода калорий
# }
user_data = {}

# Инициализация OpenAI (если ключ предоставлен)
if OPENAI_API_KEY:
    from openai import AsyncOpenAI
    openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
else:
    openai_client = None
    logger.warning("OPENAI_API_KEY не задан. Автоматический анализ калорий отключён.")


# ---------------------- Вспомогательные функции ----------------------
def get_today_entries(user_id: int):
    """Возвращает записи пользователя за сегодня."""
    if user_id not in user_data:
        return []
    today = datetime.now().date()
    return [e for e in user_data[user_id]['entries'] if e['timestamp'].date() == today]


async def analyze_meal_with_ai(photo_bytes: bytes, description: str) -> int | None:
    """
    Отправляет фото и описание в OpenAI Vision API и возвращает предполагаемые калории.
    Возвращает None при ошибке или отсутствии ключа.
    """
    if not openai_client:
        return None

    try:
        # Кодируем фото в base64
        import base64
        base64_image = base64.b64encode(photo_bytes).decode('utf-8')

        # Формируем запрос
        response = await openai_client.chat.completions.create(
            model="gpt-4-vision-preview",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Определи количество калорий в этом блюде. Название блюда: {description}. Ответ дай только числом (количество калорий). Если не можешь определить, напиши 0."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ],
                }
            ],
            max_tokens=50,
        )
        answer = response.choices[0].message.content.strip()
        # Пытаемся извлечь число из ответа
        import re
        numbers = re.findall(r'\d+', answer)
        if numbers:
            return int(numbers[0])
        else:
            logger.warning(f"Не удалось распознать число в ответе OpenAI: {answer}")
            return None
    except Exception as e:
        logger.error(f"Ошибка при обращении к OpenAI: {e}")
        return None


async def download_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bytes | None:
    """Скачивает фото из сообщения и возвращает его в виде байтов."""
    if not update.message.photo:
        return None
    # Берём самое большое фото (последнее в списке)
    photo_file = await update.message.photo[-1].get_file()
    # Скачиваем в буфер
    photo_bytes = BytesIO()
    await photo_file.download_to_memory(photo_bytes)
    return photo_bytes.getvalue()


# ---------------------- Обработчики команд ----------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Приветственное сообщение."""
    await update.message.reply_text(
        "👋 Привет! Я бот для учёта калорий.\n\n"
        "Команды:\n"
        "/setgoal <калории> — установить дневную цель\n"
        "/stats — статистика за сегодня\n"
        "/help — помощь\n\n"
        "Чтобы добавить приём пищи, отправь фото с описанием блюда в подписи."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Помощь."""
    await start(update, context)  # используем тот же текст


async def set_goal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Установка дневной нормы калорий."""
    user_id = update.effective_user.id
    try:
        goal = int(context.args[0])
        if goal <= 0:
            raise ValueError
    except (IndexError, ValueError):
        await update.message.reply_text("❌ Пожалуйста, укажи число больше 0. Пример: /setgoal 2000")
        return

    if user_id not in user_data:
        user_data[user_id] = {'goal': goal, 'entries': [], 'pending_entry': None}
    else:
        user_data[user_id]['goal'] = goal

    await update.message.reply_text(f"✅ Дневная цель установлена: {goal} ккал.")


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Показывает статистику за сегодня."""
    user_id = update.effective_user.id
    if user_id not in user_data or 'goal' not in user_data[user_id]:
        await update.message.reply_text("Сначала установи цель с помощью /setgoal <калории>.")
        return

    goal = user_data[user_id]['goal']
    today_entries = get_today_entries(user_id)
    total_calories = sum(e['calories'] for e in today_entries)
    remaining = goal - total_calories

    if today_entries:
        entries_text = "\n".join(
            [f"• {e['description']}: {e['calories']} ккал" for e in today_entries]
        )
    else:
        entries_text = "Пока нет записей."

    await update.message.reply_text(
        f"📊 Статистика за сегодня:\n\n"
        f"{entries_text}\n\n"
        f"Всего: {total_calories} ккал\n"
        f"Цель: {goal} ккал\n"
        f"Осталось: {remaining} ккал"
    )


# ---------------------- Обработчик фото ----------------------
async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обрабатывает сообщение с фото (и возможно подписью)."""
    user_id = update.effective_user.id

    # Проверяем, установлена ли цель
    if user_id not in user_data or 'goal' not in user_data[user_id]:
        await update.message.reply_text("Сначала установи цель с помощью /setgoal <калории>.")
        return

    # Получаем описание (caption) или пустую строку
    description = update.message.caption or "без описания"

    # Скачиваем фото
    photo_bytes = await download_photo(update, context)
    if not photo_bytes:
        await update.message.reply_text("Не удалось загрузить фото.")
        return

    # Пытаемся определить калории через AI
    calories = None
    if openai_client:
        await update.message.reply_text("🔍 Анализирую блюдо...")
        calories = await analyze_meal_with_ai(photo_bytes, description)

    if calories is not None:
        # Успешный автоанализ
        # Сохраняем запись
        entry = {
            'timestamp': datetime.now(),
            'calories': calories,
            'description': description,
            'photo_id': update.message.photo[-1].file_id
        }
        user_data[user_id].setdefault('entries', []).append(entry)
        user_data[user_id]['pending_entry'] = None  # сбрасываем ожидание
        await update.message.reply_text(
            f"🍽 Приём пищи добавлен!\n"
            f"Блюдо: {description}\n"
            f"Калории: {calories} ккал"
        )
    else:
        # Автоанализ не удался (нет ключа или ошибка) → переходим в режим ручного ввода
        # Сохраняем временные данные
        user_data[user_id]['pending_entry'] = {
            'description': description,
            'photo_id': update.message.photo[-1].file_id,
            'photo_bytes': photo_bytes  # сохраняем на случай повторной попытки
        }
        await update.message.reply_text(
            "❓ Не удалось автоматически определить калории.\n"
            "Пожалуйста, вручную укажи количество калорий для этого блюда (только число)."
        )


# ---------------------- Обработчик текстовых сообщений (для ручного ввода калорий) ----------------------
async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обрабатывает текстовые сообщения: если есть ожидающий ввод калорий, сохраняет запись."""
    user_id = update.effective_user.id
    text = update.message.text.strip()

    # Проверяем, есть ли ожидающий приём пищи
    if user_id not in user_data or user_data[user_id].get('pending_entry') is None:
        await update.message.reply_text(
            "Я не жду от тебя калории. Чтобы добавить приём пищи, отправь фото с описанием."
        )
        return

    # Пытаемся преобразовать текст в число
    try:
        calories = int(text)
        if calories <= 0:
            raise ValueError
    except ValueError:
        await update.message.reply_text("❌ Пожалуйста, введи положительное число калорий.")
        return

    # Сохраняем запись
    pending = user_data[user_id]['pending_entry']
    entry = {
        'timestamp': datetime.now(),
        'calories': calories,
        'description': pending['description'],
        'photo_id': pending['photo_id']
    }
    user_data[user_id].setdefault('entries', []).append(entry)
    user_data[user_id]['pending_entry'] = None  # очищаем ожидание

    await update.message.reply_text(
        f"✅ Приём пищи добавлен вручную!\n"
        f"Блюдо: {pending['description']}\n"
        f"Калории: {calories} ккал"
    )


# ---------------------- Запуск бота ----------------------
def main():
    if not TG_TOKEN:
        logger.error("TG_BOT_API_KEY не задан в .env")
        return

    # Создаём приложение
    app = Application.builder().token(TG_TOKEN).build()

    # Регистрируем обработчики
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("setgoal", set_goal))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    logger.info("Бот запущен...")
    app.run_polling()


if __name__ == "__main__":
    main()