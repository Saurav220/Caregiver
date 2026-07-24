# Careline local sync demo

This app now has a working FastAPI service. It saves pending requests in an encrypted SQLite database, retries them every 12 seconds, and can send them to an OpenAI-compatible Chat Completions endpoint.

## Run it

1. Create a `.env` file from `.env.example` and provide all three cloud settings. The key stays only on the server; it is never sent to the browser.
2. Install dependencies: `python -m pip install -r requirements.txt`
3. In PowerShell, load the environment variables for the current session, for example:

   ```powershell
   $env:CLOUD_LLM_URL = 'https://your-provider.example/v1/chat/completions'
   $env:CLOUD_LLM_API_KEY = 'your-key'
   $env:CLOUD_LLM_MODEL = 'your-model'
   python -m uvicorn server:app --reload --port 8000
   ```

4. Open `http://127.0.0.1:8000`.

When a cloud endpoint is unavailable or unconfigured, commands remain pending and the server automatically retries after the connection returns.
