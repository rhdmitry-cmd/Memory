"""
Telegram-бот с долгой памятью на основе документов
Использует ChromaDB для хранения эмбеддингов и proxyapi.ru для работы с OpenAI API
"""
import os
import asyncio
import logging
import aiohttp
import aiofiles
from typing import List, Dict, Optional
from pathlib import Path
import re

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message, FSInputFile
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from dotenv import load_dotenv

import chromadb
from chromadb.config import Settings

# Для работы с документами
try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

# Загрузка переменных окружения
load_dotenv()

# Настройка логирования
# Создаем директорию для логов
LOGS_DIR = Path("./logs")
LOGS_DIR.mkdir(exist_ok=True)

# Настраиваем логирование: вывод в консоль и в файл
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / "bot.log", encoding='utf-8'),
        logging.StreamHandler()  # Вывод в консоль (stdout)
    ]
)
logger = logging.getLogger(__name__)
logger.info("=" * 50)
logger.info("Бот запущен. Логи сохраняются в ./logs/bot.log")
logger.info("=" * 50)

# Константы
BOT_TOKEN = os.getenv("BOT_TOKEN")
PROXYAPI_API_KEY = os.getenv("PROXYAPI_API_KEY")
PROXYAPI_URL = "https://api.proxyapi.ru/openai/v1/chat/completions"
EMBEDDINGS_URL = "https://api.proxyapi.ru/openai/v1/embeddings"
EMBEDDINGS_MODEL = "text-embedding-ada-002"  # Используем проверенную модель
CHAT_MODEL = "gpt-3.5-turbo"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Создание директорий
DOCUMENTS_DIR = Path("./documents")
DOCUMENTS_DIR.mkdir(exist_ok=True)
MEMORY_DIR = Path("./memory")
MEMORY_DIR.mkdir(exist_ok=True)

# Инициализация ChromaDB
chroma_client = chromadb.PersistentClient(
    path=str(MEMORY_DIR),
    settings=Settings(anonymized_telemetry=False)
)

# Получение или создание коллекции
collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}
)

# Состояния FSM
class DocumentStates(StatesGroup):
    waiting_for_document = State()


# ==================== РАБОТА С ДОКУМЕНТАМИ ====================

def load_document(file_path: Path) -> str:
    """
    Загружает текст из документа (PDF, TXT, DOCX)
    
    Args:
        file_path: Путь к файлу
        
    Returns:
        Текст документа
    """
    file_ext = file_path.suffix.lower()
    text = ""
    
    try:
        if file_ext == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
                
        elif file_ext == ".pdf":
            if not PDF_AVAILABLE:
                raise ImportError("PyPDF2 не установлен. Установите: pip install PyPDF2")
            with open(file_path, "rb") as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                    
        elif file_ext in [".docx", ".doc"]:
            if not DOCX_AVAILABLE:
                raise ImportError("python-docx не установлен. Установите: pip install python-docx")
            doc = Document(file_path)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
        else:
            raise ValueError(f"Неподдерживаемый формат файла: {file_ext}")
            
        # Очистка текста
        text = re.sub(r'\s+', ' ', text).strip()
        return text
        
    except Exception as e:
        logger.error(f"Ошибка при загрузке документа {file_path}: {e}")
        raise


def split_text_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Разбивает текст на части с перекрытием
    
    Args:
        text: Исходный текст
        chunk_size: Размер чанка в символах
        overlap: Перекрытие между чанками
        
    Returns:
        Список текстовых фрагментов
    """
    logger.info(f"split_text_into_chunks: начало, длина текста: {len(text)}, chunk_size: {chunk_size}, overlap: {overlap}")
    
    if len(text) <= chunk_size:
        logger.info("split_text_into_chunks: текст меньше chunk_size, возвращаю весь текст")
        return [text]
    
    chunks = []
    start = 0
    iteration = 0
    max_iterations = (len(text) // chunk_size) + 10  # Защита от бесконечного цикла
    
    while start < len(text) and iteration < max_iterations:
        iteration += 1
        if iteration % 10 == 0:
            logger.debug(f"split_text_into_chunks: итерация {iteration}, start={start}, chunks={len(chunks)}")
        
        end = start + chunk_size
        
        # Если не последний чанк, пытаемся разбить по предложению
        if end < len(text):
            # Ищем последнюю точку, восклицательный или вопросительный знак
            last_punct = max(
                text.rfind('.', start, end),
                text.rfind('!', start, end),
                text.rfind('?', start, end)
            )
            if last_punct > start:
                end = last_punct + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        new_start = end - overlap
        if new_start <= start:  # Защита от зацикливания
            logger.warning(f"split_text_into_chunks: обнаружено зацикливание, start={start}, new_start={new_start}, принудительно увеличиваю")
            new_start = start + chunk_size - overlap
        start = new_start
        
        if start >= len(text):
            break
    
    if iteration >= max_iterations:
        logger.error(f"split_text_into_chunks: достигнут лимит итераций {max_iterations}")
    
    logger.info(f"split_text_into_chunks: завершено, создано {len(chunks)} чанков за {iteration} итераций")
    return chunks


# ==================== РАБОТА С ЭМБЕДДИНГАМИ ====================

async def embed_chunks(chunks: List[str], document_id: str, status_msg=None) -> bool:
    """
    Создает эмбеддинги для текстовых фрагментов и сохраняет в ChromaDB
    
    Args:
        chunks: Список текстовых фрагментов
        document_id: Уникальный идентификатор документа
        status_msg: Сообщение для обновления прогресса (опционально)
        
    Returns:
        True если успешно, False в случае ошибки
    """
    try:
        if not PROXYAPI_API_KEY:
            error_msg = "PROXYAPI_API_KEY не найден в переменных окружения"
            logger.error(error_msg)
            if status_msg:
                await status_msg.edit_text(f"❌ {error_msg}")
            return False
        
        headers = {
            "Authorization": f"Bearer {PROXYAPI_API_KEY}",
            "Content-Type": "application/json"
        }
        
        # Создаем эмбеддинги для всех чанков
        embeddings = []
        ids = []
        metadatas = []
        total_chunks = len(chunks)
        
        logger.info(f"Начинаю создание эмбеддингов для {total_chunks} чанков документа {document_id}")
        logger.info(f"Создаю HTTP сессию...")
        
        async with aiohttp.ClientSession() as session:
            logger.info(f"HTTP сессия создана, начинаю обработку чанков...")
            for i, chunk in enumerate(chunks):
                logger.info(f"Обрабатываю чанк {i+1}/{total_chunks}, длина: {len(chunk)} символов")
                
                # Обновляем прогресс каждые 5 чанков или на последнем
                if status_msg and (i % 5 == 0 or i == total_chunks - 1):
                    try:
                        await status_msg.edit_text(
                            f"🧠 Создаю векторное представление...\n"
                            f"Обработано: {i + 1} / {total_chunks} частей"
                        )
                    except Exception as e:
                        logger.warning(f"Ошибка обновления сообщения: {e}")
                
                payload = {
                    "model": EMBEDDINGS_MODEL,
                    "input": chunk
                }
                
                try:
                    # Логируем первый запрос для отладки
                    if i == 0:
                        logger.info(f"Отправляю первый запрос на создание эмбеддинга")
                        logger.info(f"  URL: {EMBEDDINGS_URL}")
                        logger.info(f"  Model: {EMBEDDINGS_MODEL}")
                        logger.info(f"  Chunk length: {len(chunk)}")
                        logger.info(f"  Headers: Authorization={'Bearer ' + PROXYAPI_API_KEY[:10] + '...' if PROXYAPI_API_KEY else 'None'}")
                    
                    logger.info(f"Отправляю POST запрос для чанка {i+1}...")
                    async with session.post(
                        EMBEDDINGS_URL,
                        json=payload,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=30)
                    ) as response:
                        logger.info(f"Получен ответ для чанка {i+1}: status={response.status}")
                        if i == 0:
                            logger.info(f"Полный заголовок ответа: {dict(response.headers)}")
                        if response.status == 200:
                            data = await response.json()
                            if i == 0:
                                logger.info(f"Полный ответ API (первые 500 символов): {str(data)[:500]}")
                            
                            if "data" in data and len(data["data"]) > 0:
                                embedding = data["data"][0]["embedding"]
                                embeddings.append(embedding)
                                
                                # Создаем уникальный ID для чанка
                                chunk_id = f"{document_id}_chunk_{i}"
                                ids.append(chunk_id)
                                metadatas.append({
                                    "document_id": document_id,
                                    "chunk_index": i,
                                    "text": chunk[:200]  # Первые 200 символов для метаданных
                                })
                                logger.debug(f"Создан эмбеддинг для чанка {i+1}/{total_chunks}")
                            else:
                                error_msg = f"Неожиданный формат ответа для эмбеддинга. Полный ответ: {data}"
                                logger.error(error_msg)
                                if status_msg:
                                    await status_msg.edit_text(f"❌ Ошибка формата ответа API. Проверьте логи.")
                                return False
                        else:
                            text = await response.text()
                            error_msg = f"Ошибка API при создании эмбеддинга: {response.status}, {text}"
                            logger.error(error_msg)
                            if status_msg:
                                await status_msg.edit_text(f"❌ Ошибка API: {error_msg[:200]}")
                            return False
                            
                except asyncio.TimeoutError:
                    error_msg = f"Таймаут при создании эмбеддинга для чанка {i+1}"
                    logger.error(error_msg)
                    if status_msg:
                        await status_msg.edit_text(f"❌ {error_msg}")
                    return False
                except Exception as e:
                    error_msg = f"Ошибка при создании эмбеддинга для чанка {i+1}: {str(e)}"
                    logger.error(error_msg)
                    if status_msg:
                        await status_msg.edit_text(f"❌ {error_msg[:200]}")
                    return False
        
        # Сохраняем в ChromaDB
        if status_msg:
            try:
                await status_msg.edit_text("💾 Сохраняю в базу данных...")
            except Exception:
                pass
        
        if embeddings:
            try:
                collection.add(
                    embeddings=embeddings,
                    documents=chunks,
                    ids=ids,
                    metadatas=metadatas
                )
                logger.info(f"Сохранено {len(embeddings)} эмбеддингов для документа {document_id}")
                return True
            except Exception as e:
                error_msg = f"Ошибка при сохранении в ChromaDB: {str(e)}"
                logger.error(error_msg)
                if status_msg:
                    await status_msg.edit_text(f"❌ {error_msg[:200]}")
                return False
        else:
            error_msg = "Не удалось создать эмбеддинги"
            logger.error(error_msg)
            if status_msg:
                await status_msg.edit_text(f"❌ {error_msg}")
            return False
            
    except Exception as e:
        error_msg = f"Ошибка при создании эмбеддингов: {str(e)}"
        logger.error(error_msg)
        if status_msg:
            try:
                await status_msg.edit_text(f"❌ {error_msg[:200]}")
            except Exception:
                pass
        return False


# ==================== ПОИСК РЕЛЕВАНТНОГО КОНТЕКСТА ====================

async def retrieve_context(query: str, top_k: int = 3) -> List[str]:
    """
    Ищет релевантные фрагменты документа по запросу пользователя
    
    Args:
        query: Вопрос пользователя
        top_k: Количество релевантных фрагментов для возврата
        
    Returns:
        Список релевантных текстовых фрагментов
    """
    try:
        headers = {
            "Authorization": f"Bearer {PROXYAPI_API_KEY}",
            "Content-Type": "application/json"
        }
        
        # Создаем эмбеддинг для запроса
        payload = {
            "model": EMBEDDINGS_MODEL,
            "input": query
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                EMBEDDINGS_URL,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    if "data" in data and len(data["data"]) > 0:
                        query_embedding = data["data"][0]["embedding"]
                        
                        # Поиск в ChromaDB
                        results = collection.query(
                            query_embeddings=[query_embedding],
                            n_results=top_k
                        )
                        
                        if results["documents"] and len(results["documents"][0]) > 0:
                            return results["documents"][0]
                        else:
                            return []
                    else:
                        logger.error("Не удалось создать эмбеддинг для запроса")
                        return []
                else:
                    text = await response.text()
                    logger.error(f"Ошибка API при создании эмбеддинга запроса: {response.status}, {text}")
                    return []
                    
    except Exception as e:
        logger.error(f"Ошибка при поиске контекста: {e}")
        return []


# ==================== ГЕНЕРАЦИЯ ОТВЕТА ====================

async def answer_question(question: str, context: List[str]) -> Optional[str]:
    """
    Генерирует ответ на вопрос на основе найденного контекста
    
    Args:
        question: Вопрос пользователя
        context: Список релевантных фрагментов документа
        
    Returns:
        Ответ модели или None в случае ошибки
    """
    if not context:
        return "Извините, не удалось найти релевантную информацию в документах."
    
    # Формируем промпт с контекстом
    context_text = "\n\n".join([f"[Фрагмент {i+1}]\n{chunk}" for i, chunk in enumerate(context)])
    
    system_prompt = """Ты помощник, который отвечает на вопросы на основе предоставленных фрагментов документа.
Важно:
- Отвечай ТОЛЬКО на основе предоставленного контекста
- Если информации в контексте недостаточно, скажи об этом
- Не выдумывай факты, которых нет в документе
- Отвечай на русском языке
- Будь точным и конкретным"""
    
    user_prompt = f"""Контекст из документа:

{context_text}

Вопрос: {question}

Ответ:"""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    payload = {
        "model": CHAT_MODEL,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 1000
    }
    
    headers = {
        "Authorization": f"Bearer {PROXYAPI_API_KEY}",
        "Content-Type": "application/json"
    }
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                PROXYAPI_URL,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=90)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    if "choices" in data and len(data["choices"]) > 0:
                        answer = data["choices"][0]["message"]["content"]
                        return answer
                    else:
                        logger.error(f"Неожиданный формат ответа: {data}")
                        return None
                else:
                    text = await response.text()
                    logger.error(f"Ошибка API: {response.status}, {text}")
                    return None
                    
    except Exception as e:
        logger.error(f"Ошибка при генерации ответа: {e}")
        return None


# ==================== TELEGRAM BOT HANDLERS ====================

async def cmd_start(message: Message):
    """Обработчик команды /start"""
    await message.answer(
        "👋 Привет! Я бот с долгой памятью.\n\n"
        "📄 Загрузи документ (PDF, TXT или DOCX) командой /upload\n"
        "❓ Задай вопрос по документу, и я найду ответ на основе загруженных документов."
    )


async def cmd_upload(message: Message, state: FSMContext):
    """Обработчик команды /upload"""
    logger.info(f"Команда /upload от пользователя {message.from_user.id}")
    await state.set_state(DocumentStates.waiting_for_document)
    current_state = await state.get_state()
    logger.info(f"Состояние установлено: {current_state}")
    await message.answer(
        "📤 Отправь мне файл (PDF, TXT или DOCX).\n"
        "Я сохраню его и создам векторное представление для поиска."
    )


async def handle_document(message: Message, state: FSMContext, bot: Bot):
    """Обработчик загрузки документа"""
    logger.info(f"Получен документ от пользователя {message.from_user.id}")
    logger.info(f"Тип сообщения: {type(message)}")
    logger.info(f"Есть document: {message.document is not None}")
    
    if not message.document:
        logger.warning("Сообщение не содержит document")
        await message.answer("❌ Пожалуйста, отправь файл как документ.")
        return
    
    file_name = message.document.file_name
    file_ext = Path(file_name).suffix.lower()
    logger.info(f"Имя файла: {file_name}, расширение: {file_ext}")
    
    if file_ext not in [".pdf", ".txt", ".docx", ".doc"]:
        logger.warning(f"Неподдерживаемый формат файла: {file_ext}")
        await message.answer("❌ Поддерживаются только файлы: PDF, TXT, DOCX")
        await state.clear()
        return
    
    # Отправляем сообщение о начале обработки
    logger.info(f"Начинаю обработку документа {file_name}")
    status_msg = await message.answer("⏳ Обрабатываю документ...")
    
    try:
        # Скачиваем файл
        logger.info(f"Получаю информацию о файле: {message.document.file_id}")
        file_info = await bot.get_file(message.document.file_id)
        file_path = DOCUMENTS_DIR / file_name
        logger.info(f"Путь для сохранения: {file_path}")
        
        # Скачиваем файл через bot.download_file
        # В aiogram 3.x download_file возвращает поток (BytesIO или подобный)
        logger.info("Начинаю скачивание файла...")
        file_content = await bot.download_file(file_info.file_path)
        logger.info("Файл скачан, сохраняю на диск...")
        
        # Сохраняем содержимое в файл
        # file_content.read() возвращает bytes синхронно (не awaitable)
        async with aiofiles.open(file_path, 'wb') as f:
            content = file_content.read()  # Синхронное чтение, не await
            await f.write(content)
        logger.info(f"Файл сохранен: {file_path}, размер: {len(content)} байт")
        
        # Загружаем текст
        await status_msg.edit_text("📖 Извлекаю текст из документа...")
        logger.info("Начинаю извлечение текста из документа...")
        text = load_document(file_path)
        logger.info(f"Текст извлечен, длина: {len(text)} символов")
        
        if not text or len(text.strip()) < 50:
            await status_msg.edit_text("❌ Не удалось извлечь текст из документа или документ слишком короткий.")
            file_path.unlink()
            await state.clear()
            return
        
        # Разбиваем на чанки
        await status_msg.edit_text("✂️ Разбиваю документ на части...")
        logger.info("Начинаю разбиение текста на чанки...")
        logger.info(f"Параметры разбиения: CHUNK_SIZE={CHUNK_SIZE}, CHUNK_OVERLAP={CHUNK_OVERLAP}")
        logger.info(f"Длина текста для разбиения: {len(text)}")
        # Освобождаем event loop перед синхронной операцией
        await asyncio.sleep(0)
        try:
            logger.info("Вызываю split_text_into_chunks...")
            chunks = split_text_into_chunks(text)
            logger.info(f"Функция split_text_into_chunks завершена, получено {len(chunks)} чанков")
            await asyncio.sleep(0)  # Освобождаем event loop после синхронной операции
            logger.info(f"Текст разбит на {len(chunks)} частей")
        except Exception as e:
            logger.error(f"Ошибка при разбиении текста на чанки: {e}", exc_info=True)
            raise
        if len(chunks) > 0:
            logger.info(f"Первый чанк (первые 100 символов): {chunks[0][:100]}")
            logger.info(f"Последний чанк (первые 100 символов): {chunks[-1][:100]}")
        
        # Создаем эмбеддинги и сохраняем
        await status_msg.edit_text(f"🧠 Создаю векторное представление ({len(chunks)} частей)...")
        document_id = f"{message.from_user.id}_{file_name}_{message.message_id}"
        logger.info(f"Начинаю создание эмбеддингов для документа {document_id}")
        logger.info(f"Количество чанков для обработки: {len(chunks)}")
        logger.info(f"URL для эмбеддингов: {EMBEDDINGS_URL}")
        logger.info(f"Модель эмбеддингов: {EMBEDDINGS_MODEL}")
        logger.info(f"API ключ установлен: {bool(PROXYAPI_API_KEY)}")
        success = await embed_chunks(chunks, document_id, status_msg)
        logger.info(f"Результат создания эмбеддингов: {success}")
        
        if success:
            await status_msg.edit_text(
                f"✅ Документ успешно обработан!\n\n"
                f"📄 Файл: {file_name}\n"
                f"📊 Частей: {len(chunks)}\n"
                f"💾 Сохранено в память\n\n"
                f"Теперь можешь задавать вопросы по этому документу!"
            )
        else:
            await status_msg.edit_text("❌ Ошибка при создании векторного представления.")
            file_path.unlink()
        
        await state.clear()
        
    except Exception as e:
        logger.error(f"Ошибка при обработке документа: {e}")
        await status_msg.edit_text(f"❌ Ошибка при обработке документа: {str(e)}")
        await state.clear()


async def handle_question(message: Message):
    """Обработчик вопросов пользователя"""
    question = message.text.strip()
    
    if len(question) < 5:
        await message.answer("❌ Вопрос слишком короткий. Задай более развернутый вопрос.")
        return
    
    # Показываем индикатор печати
    await message.bot.send_chat_action(message.chat.id, "typing")
    
    status_msg = await message.answer("🔍 Ищу релевантную информацию...")
    
    try:
        # Ищем контекст
        context = await retrieve_context(question, top_k=3)
        
        if not context:
            await status_msg.edit_text(
                "❌ Не найдено релевантной информации в документах.\n"
                "Убедись, что ты загрузил документ командой /upload"
            )
            return
        
        # Генерируем ответ
        await status_msg.edit_text("🤔 Формирую ответ на основе документа...")
        answer = await answer_question(question, context)
        
        if answer:
            await status_msg.edit_text(f"💬 Ответ:\n\n{answer}")
        else:
            await status_msg.edit_text("❌ Ошибка при генерации ответа.")
            
    except Exception as e:
        logger.error(f"Ошибка при обработке вопроса: {e}")
        await status_msg.edit_text(f"❌ Ошибка: {str(e)}")


# ==================== MAIN ====================

async def main():
    """Главная функция запуска бота"""
    if not BOT_TOKEN:
        raise ValueError("BOT_TOKEN не найден в переменных окружения")
    if not PROXYAPI_API_KEY:
        raise ValueError("PROXYAPI_API_KEY не найден в переменных окружения")
    
    # Инициализация бота
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher(storage=MemoryStorage())
    
    # Регистрация обработчиков
    dp.message.register(cmd_start, Command("start"))
    dp.message.register(cmd_upload, Command("upload"))
    # Обработчик документов в состоянии ожидания
    dp.message.register(
        handle_document,
        DocumentStates.waiting_for_document,
        F.document
    )
    # Обработчик текстовых вопросов
    dp.message.register(handle_question, F.text)
    
    logger.info("Бот запущен!")
    logger.info("Обработчики зарегистрированы:")
    logger.info("  - /start")
    logger.info("  - /upload")
    logger.info("  - handle_document (состояние: waiting_for_document, фильтр: F.document)")
    logger.info("  - handle_question (фильтр: F.text)")
    
    # Запуск polling
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Бот остановлен пользователем")

