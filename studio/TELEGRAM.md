# Telegram in Unsloth Studio

Chat with Studio from Telegram through a bot you own. Studio long-polls the Bot API
itself, so nothing has to reach your computer from the internet.

## Set it up

1. In Telegram, open [@BotFather](https://t.me/BotFather), send `/newbot`, and pick a
   name and a username ending in `bot`. BotFather replies with a token like
   `123456789:AAH...`.
2. In Studio, open **Settings → Connectors → Telegram**, paste the token and choose
   **Connect**. The bot starts at once and again each time Studio starts, until you
   choose **Stop** or **Remove connector**.
3. Send your bot any message. It replies with a 6-character pairing code. Studio lists
   the request under **Pairing requests**; choose **Approve** and the bot confirms.
4. Send another message. Studio answers with the chat model that is loaded and saves
   the conversation as a chat titled `Telegram · @you`, in the normal chat list.

Once connected, Telegram is listed under **Your connectors** with its status. Only the
installation owner sees it. The token is saved encrypted with the other Studio
credentials and is never shown again, returned by the API or logged.

## Who can talk to the bot

Anyone can find a bot and message it, so Studio answers only paired Telegram users.
A stranger gets a pairing code (at most twice; the code expires after an hour, and at
most 3 wait at once) and nothing reaches the model. **Remove** a paired user to cut them
off. Group chats are ignored: only direct messages are read. Bot commands other than
`/start` go to the model as text.

## Replies, files and tools

- Each message is one chat turn with the loaded model, using the chat's history, your
  system prompt and memory. If no model is loaded the bot says so; it never loads one.
- Studio shows "typing…" while it works and sends replies as plain text, split at
  Telegram's 4096-character limit.
- Photos and image files go to the model when it can read images; text files (up to
  10 MB, trimmed to fit) are attached as text. Other files are refused with a short reply.
- Tool calls are off for Telegram until you turn on **Allow tool calls**. Then a
  Telegram chat uses the tools you turned on in Chat (web search, code, MCP servers)
  with your Chat permission mode. A call that needs approval arrives as a message with
  **Allow** and **Deny** buttons; no answer within 5 minutes denies it. Studio's other
  rules still apply: `--disable-tools`, and Cloudflare HTTPS with **Allow tool calls**
  off, turn tools off for Telegram too.

## Status

**Conflict** means another program is reading this bot's updates (Telegram allows one
reader per token, and a webhook counts too). Stop the other program or delete the
webhook; Studio retries on its own. **Token rejected** means Telegram refused the
token: paste a new one from BotFather.

## Development

`UNSLOTH_STUDIO_TELEGRAM_API_BASE` points the bot at another Bot API server (default
`https://api.telegram.org`). It exists for tests and local fakes only.
