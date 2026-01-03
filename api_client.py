"""Клиент для работы с ProxyAPI.ru"""
import aiohttp
import asyncio
import logging
from typing import List, Dict, Optional
from config import PROXYAPI_URL, PROXYAPI_API_KEY, MODEL

logger = logging.getLogger(__name__)


class ProxyAPIClient:
    """Клиент для работы с ProxyAPI.ru OpenAI API"""
    
    def __init__(self):
        self.url = PROXYAPI_URL
        self.api_key = PROXYAPI_API_KEY
        self.model = MODEL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
    
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000
    ) -> Optional[str]:
        """
        Отправить асинхронный запрос на генерацию ответа
        
        Args:
            messages: Список сообщений в формате [{"role": "user", "content": "..."}]
            model: Модель для использования (по умолчанию из config)
            temperature: Температура генерации
            max_tokens: Максимальное количество токенов
        
        Returns:
            Ответ ассистента или None в случае ошибки
        """
        payload = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        timeout = aiohttp.ClientTimeout(total=90)  # Увеличенный таймаут для GPT-4
        
        try:
            logger.info(f"Отправка запроса к ProxyAPI.ru: model={payload['model']}, messages_count={len(messages)}")
            logger.debug(f"Параметры запроса: temperature={temperature}, max_tokens={max_tokens}")
            
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    self.url,
                    json=payload,
                    headers=self.headers
                ) as response:
                    logger.info(f"Статус ответа: {response.status}")
                    
                    if response.status == 200:
                        data = await response.json()
                        if "choices" in data and len(data["choices"]) > 0:
                            answer = data["choices"][0]["message"]["content"]
                            logger.info(f"Успешный ответ от API, длина: {len(answer)} символов")
                            return answer
                        else:
                            logger.error(f"Неожиданный формат ответа: {data}")
                            return None
                    else:
                        text = await response.text()
                        logger.error(f"Ошибка API: {response.status}, {text}")
                        return None
                        
        except asyncio.TimeoutError:
            logger.error("Таймаут при запросе к ProxyAPI.ru")
            return None
        except aiohttp.ClientError as e:
            logger.error(f"Ошибка клиента при запросе к ProxyAPI.ru: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Неожиданная ошибка: {str(e)}")
            return None

