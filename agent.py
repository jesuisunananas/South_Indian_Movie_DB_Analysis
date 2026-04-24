from dotenv import load_dotenv
import sqlite3

load_dotenv()
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
client=genai.Client()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
os.makedirs('evidence', exist_ok=True)