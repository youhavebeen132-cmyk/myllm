# CJ — Your AI space

A responsive AI chat website with multiple local chat rooms, voice dictation where supported, and a secure server-side OpenAI API route.

## Deploy

1. Import this GitHub repository into Vercel: https://vercel.com/new
2. In Vercel, open **Project → Settings → Environment Variables**.
3. Add `OPENAI_API_KEY` with your own OpenAI API key.
4. Optionally add `OPENAI_MODEL` with value `gpt-4.1-mini`.
5. Redeploy, then open the Vercel URL on your computer or iPad.

## Important

- Keep the API key in Vercel's server-side environment variables. Never put it in `index.html` or `app.js`.
- ChatGPT subscriptions and API billing are separate; API use may incur charges.
- Chat rooms are stored in the current browser's local storage. This version does not sync chat history between devices or provide shared multi-user rooms.
- Microphone dictation depends on browser support and microphone permission.
