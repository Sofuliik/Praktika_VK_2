# Поиск по внутренним регламентам (RAG + Qdrant)

Учебная работа, вариант 3. Вопрос на русском -> поиск по регламентам компании ->
в выдаче название документа, раздел и фрагмент.

## Запуск

### Подготовка
- mkdir -p evidence
- docker compose config --quiet        

### Подняла Qdrant
- docker compose up -d
- docker ps | tee evidence/01-docker-ps.txt
Также открыла и посмотрела http://localhost:6333/dashboard 

### Собрала образ
- docker compose build rag

### Индексация 
- docker compose run --rm -T rag index | tee evidence/02-index.txt
- docker compose run --rm -T rag index | tee -a evidence/02-index.txt

### Состояние коллекции
- docker compose run --rm -T rag info | tee evidence/03-collection.txt

### Поиск 
- docker compose run --rm -T rag search "Сколько дней длится отпуск?" | tee evidence/05-search.txt
- docker compose run --rm -T rag search --mode words "ПР-2024-17" | tee -a evidence/05-search.txt
- docker compose run --rm -T rag search --mode semantic "ПР-2024-17" | tee -a evidence/05-search.txt
- docker compose run --rm -T rag search --doc "Регламент отпусков" "заявление" | tee -a evidence/05-search.txt

### Оценка
- docker compose run --rm -T rag evaluate | tee evidence/04-metrics.txt

### Версионирование 

Открыла data/docs/vacation.md и поменяла «28 календарных дней» на «30 календарных дней». Далее выполнила:
- docker compose run --rm -T rag index | tee evidence/07-new-version.txt
- docker compose run --rm -T rag info | tee -a evidence/07-new-version.txt
- docker compose run --rm -T rag search "Сколько дней длится ежегодный отпуск?" | tee -a evidence/07-new-version.txt

## Файлы
- library.py - чтение документов, нарезка, эмбеддинги, словарные веса
- rag.py - команды index / info / search / evaluate, генерация
- cases.json - вопросы и эталонные разделы для оценки
- data/docs/ - документы
- evidence/ - выводы команд и скриншоты