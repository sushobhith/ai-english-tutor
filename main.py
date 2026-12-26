import asyncio
from io import BytesIO
from html import escape
import json
import subprocess
import os
import speech_recognition as sr
import analyse as an

from dotenv import find_dotenv, load_dotenv
from reportlab.lib.pagesizes import letter
from reportlab.platypus import Paragraph, SimpleDocTemplate
from reportlab.lib.styles import getSampleStyleSheet
from typing import Final
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

load_dotenv(find_dotenv())

TOKEN: Final = os.getenv('TELEGRAM_BOT_TOKEN') 
BOT_USERNAME = '@EnghlishCoachBot'


#Commands
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Hello! Welcome to the English Coach Bot")

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("I can help you improve your spoken english. Make sure you reply by recording a voice message")

async def custom_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Hello! Welcome to the English Coach Bot")


# Responses
def handle_response(text: str) -> str:    
    processedtext: str = text.lower()

    if 'hello' in processedtext:
        return '''Hey there!, welcome to the English Coach Bot. I can help you improve your spoken english. Make sure you reply by recording a voice message.'''   

    if 'how are you' in processedtext:
        return 'I am good!' 

    
    return 'I didnt understamd what you are saying' 

# Handle incoming messages
async def handle_message(update: Update, context: ContextTypes):
  message_type: str = update.message.chat.type
  text: str = update.message.text

  # Log users
  print(f'User ({update.message.chat.id}) in {message_type}: "{text}" ')

  # Handle message type
  if message_type == 'group':
      if BOT_USERNAME in text:
          new_text: str = text.replace(BOT_USERNAME, '').strip()
          response: str = handle_response(new_text)
      else:
          return
  else:
      response: str = handle_response(text)

  # Reply
  print('Bot:', response)
  await update.message.reply_text(response)

def transcribe(voice):
    converted = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1",
         "-ar", "16000", "-f", "s16le", "pipe:1"],
        input=voice, stdout=subprocess.PIPE, check=True, timeout=45,
    )
    recognizer = sr.Recognizer()
    recognizer.operation_timeout = 45
    return recognizer.recognize_google(sr.AudioData(converted.stdout, 16000, 2), language="en")


def render_analysis(analysis_json):
    report = BytesIO()
    styles = getSampleStyleSheet()
    parts = [Paragraph("English coaching report", styles["Title"])]
    for category, item in json.loads(analysis_json).items():
        heading = f"{escape(category)}: {item['score']}/10"
        parts.extend([Paragraph(heading, styles["Heading2"]),
                      Paragraph(escape(item["suggestion"]), styles["BodyText"])])
    SimpleDocTemplate(report, pagesize=letter).build(parts)
    return report.getvalue()


async def handle_audio_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    try:
        audio = await context.bot.get_file(message.voice.file_id)
        voice = await audio.download_as_bytearray()
        transcript = await asyncio.to_thread(transcribe, voice)
        result = await asyncio.to_thread(an.get_completion, transcript)
        report = await asyncio.to_thread(render_analysis, result)
    except sr.UnknownValueError:
        await message.reply_text("I couldn't understand that recording. Please try again.")
        return
    except Exception as exc:
        # Avoid logging transcripts, provider messages or authenticated file URLs.
        print("Voice analysis failed:", type(exc).__name__)
        await message.reply_text("I couldn't generate a report. Please try again later.")
        return
    await message.reply_document(document=report, filename="english-coaching.pdf")


# Error handler
async def error(update: Update, context: ContextTypes):
    print("Bot error:", type(context.error).__name__)


def main():
    print('Starting up bot...')
    app = Application.builder().token(TOKEN).build()

    # Commands
    app.add_handler(CommandHandler('start', start_command))
    app.add_handler(CommandHandler('help', help_command))
    app.add_handler(CommandHandler('custom', custom_command))

    # Messages
    app.add_handler(MessageHandler(filters.TEXT, handle_message))
    app.add_handler(MessageHandler(filters.VOICE, handle_audio_message))

    # Errors
    app.add_error_handler(error)

    # Define a poll interval
    print('Polling...')
    app.run_polling(poll_interval=5)


if __name__ == '__main__':
    main()
