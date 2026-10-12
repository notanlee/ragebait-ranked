# Ragebait Ranked

A real-time chat game where you try to make your opponent lose their cool, and stay calm yourself. Each side gets a turn to bait, then everyone chats freely. When the timer runs out, an AI referee reads the chat and decides who got ragebaited. Ranked matches move your Elo.

> [!WARNING]
> **The AI judges have usage limits.** Matches are judged with **free tiers** of Gemini, Groq, Mistral and OpenRouter, and every free tier caps how many requests you can make per minute and per day. Those caps are set by each provider and change without notice.
> - If one provider is busy or out of quota, the next one is tried. If **all** of them fail, the match is decided by the built-in **rule engine** (no AI). The result screen then says "Judged by rule engine".
> - Free models are often overloaded ("high demand", HTTP 429), so judging can take 5–30 seconds.
> - With many players, free quotas will run out. For real traffic, use a paid key (for example `ANTHROPIC_API_KEY`) or expect more rule-engine verdicts.
> - Never commit API keys. Keep them in `.env` locally and in your host's environment settings.

## Features

- **Three modes:** Unranked, Ranked 1v1 and Ranked 2v2 (team-average Elo, K = 32).
- **Match flow:**
  1. Vote on the length: 30s, 1 min or 2 min.
  2. Each side gets a 10s bait turn.
  3. Free chat until the timer runs out.
  4. The AI judges the chat.
- **Rage quit = forfeit:** leaving mid-match ends the match immediately, and the quitter's team loses.
- **Bots:** Easy, Normal or Hard, available from the queue screen. Bots speak lines from the rulebook and read your messages with the same engine as the judge. Hard bots counter-bait what you say.
- **The rulebook** (`rulebook.json`): 1,365 rules.
  - 728 *tilt* rules: signs of being ragebaited.
  - 595 *bait* rules: credit for good baiting.
  - 42 *redline* rules: automatic loss, e.g. threats, "kys", doxxing, harassment, hate speech.
  - The AI only receives the rules a chat actually triggered, which keeps prompts at about 800 tokens.
- **Accounts:** username + password, stored in Postgres (Supabase). Passwords are hashed with scrypt, and sessions use signed tokens.

## Run locally

Needs **Node 22+** and a Postgres database (Supabase works).

```bash
npm install
npm start          # http://localhost:3000
npm test           # self-check: Elo, auth, rulebook integrity, judge, bots
npm run judges     # sends a sample chat to every configured AI judge
```

Create a `.env` file in the project root. It is git-ignored; never commit it.

```env
DATABASE_URL=postgresql://user:password@host:5432/postgres
SESSION_SECRET=<long random string>

# AI judges — all optional, tried in this order; missing ones are skipped
GEMINI_API_KEY=
GROQ_API_KEY=
MISTRAL_API_KEY=
OPENROUTER_API_KEY=
ANTHROPIC_API_KEY=
```

With no AI keys at all, the game still works: every match is judged by the rule engine.

To pin a specific model, add `GEMINI_MODEL`, `GROQ_MODEL`, `MISTRAL_MODEL` or `OPENROUTER_MODEL`.

## Database

One table:

```sql
create table public.players (
  username text primary key check (username ~ '^[A-Za-z0-9_.-]{3,16}$'),
  password_hash text not null,
  elo int not null default 1000,
  wins int not null default 0,
  losses int not null default 0,
  created_at timestamptz not null default now()
);
create unique index on public.players (lower(username));
create index on public.players (elo desc);
alter table public.players enable row level security;
revoke all on public.players from anon, authenticated;
```

The server should connect as its own login role. Give that role only select, insert and update on `players`, plus an RLS policy that lets it see the rows.

## Deploy (Render)

The game needs a long-running WebSocket server. **Vercel and other serverless hosts won't work.** The repo includes a Render blueprint (`render.yaml`):

1. In Render, go to **New → Blueprint** and pick this repo.
2. Fill in `DATABASE_URL` and the AI keys. Paste only the value, without the `NAME=` part and without quotes. `SESSION_SECRET` is generated automatically.
3. Check the logs for `database: connected`.

On the free plan, the service sleeps after about 15 minutes with no visitors, and the first visit afterwards takes about 30 seconds to wake it. Matches in progress during a restart are lost; accounts and Elo are safe.

## Project layout

| File | What it is |
|---|---|
| `server.js` | HTTP + WebSocket server: matchmaking, timers, rule engine, AI judges, bots, accounts |
| `public/index.html` | The entire client (one page) |
| `rulebook.json` | The 1,365-rule rulebook, with research sources |
| `render.yaml` | Render deployment blueprint |
