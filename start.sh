#!/bin/bash
python telegram_bot.py &
uvicorn facebook_bot:app --host 0.0.0.0 --port ${PORT:-8000}
