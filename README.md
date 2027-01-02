# Tangerina Discord Bot

[![Tests](https://github.com/Marcelo-Barella/Tangerina/actions/workflows/test.yml/badge.svg)](https://github.com/Marcelo-Barella/Tangerina/actions/workflows/test.yml)

Sistema de bot do Discord inteligente com suporte a múltiplos provedores de IA (xAI Grok, ZhipuAI GLM, OpenAI GPT, Google Gemini), com capacidades de chamada de funções para controle de música, voz e interações Discord. O bot conversa em português brasileiro por texto e por voz.

## Sumário

- [Arquitetura](#arquitetura)
- [Requisitos e instalação](#requisitos)
- [Configuração](#configuração)
- [Provedores](#provedores)
- [Variáveis de Ambiente](#variáveis-de-ambiente)
- [Uso](#uso)
- [Comandos de Voz](#comandos-de-voz)
- [Deploy com Docker](#deploy-com-docker)
- [Testes](#testes)
- [Regra de Engenharia](#regra-de-engenharia)
- [Solução de Problemas](#solução-de-problemas)
- [API REST Endpoints](#api-rest-endpoints)

## Arquitetura

O bot roda em um único processo Python (`app.py`). O cliente do Discord usa o loop asyncio principal e a API REST (Flask) roda em uma thread separada na porta 5000. Chat, transcrição (STT) e síntese de voz (TTS) têm provedores independentes, que podem ser APIs na nuvem ou serviços locais (sidecars) em Docker.

```mermaid
flowchart LR
    Discord[Discord] <--> Bot[tangerina-bot]
    Bot --> Chat[Chat: xAI, Zhipu, OpenAI, Gemini]
    Bot --> STT[STT: xAI, OpenAI, Zhipu]
    Bot --> Whisper[whisper-asr :5002]
    Bot --> TTS[TTS: xAI, ElevenLabs]
    Bot --> Piper[piper-tts :5001]
    Bot --> Omni[omnivoice-tts :5003]
    Bot --> Mem[(ChromaDB)]
```

**Fluxo de texto:** quando uma mensagem contém "tangerina", menciona o bot ou o cargo dele, ou chega por DM, o chatbot escolhido processa o pedido, executa ferramentas (música, canais de voz, TTS, busca na web) e responde no mesmo canal. Menções a `@everyone` e `@here` não acionam o bot.

**Fluxo de voz:**

1. O áudio do Discord é descriptografado (DAVE) e decodificado. A fala de cada usuário é detectada pela energia do áudio e capturada por inteiro.
2. Após 0,7 s de silêncio, a fala é convertida em WAV mono e transcrita pelo provedor de STT.
3. A palavra de ativação "tangerina" é procurada na transcrição, com tolerância a erros de grafia.
4. Comandos de música são executados diretamente. No modo de escuta, a pergunta vai para o chatbot.
5. A resposta é enviada por texto e falada no canal pelo provedor de TTS.

### Estrutura do Projeto

```
Tangerina/
├── app.py                  # Inicialização, escolha de provedores e eventos do Discord
├── flask_routes.py         # API REST
├── chatbot/                # Provedores de IA, ferramentas, memória e busca na web
│   ├── model_helper.py     # Base comum dos chatbots e chamada de ferramentas
│   ├── xai_integration.py
│   ├── xai_config.py       # Configuração e cliente HTTP da xAI
│   ├── chat_fallback.py    # Troca de provedor quando o chat falha
│   ├── provider_errors.py  # Classificação de erros dos provedores
│   ├── zhipu_integration.py
│   ├── openai_integration.py
│   ├── gemini_integration.py
│   └── memory_manager.py   # Memória de longo prazo (ChromaDB)
├── features/
│   ├── discord/            # Gatilhos e envio de respostas
│   ├── music/              # Conexão de voz e música (YouTube, Spotify)
│   ├── tts/                # Síntese de voz e reprodução
│   ├── voice/              # Captura, DAVE, transcrição, palavra de ativação e avisos sonoros
│   └── voice_perf.py       # Logs de desempenho de voz
├── docker-compose.prod.yaml # Stack de produção
├── deploy/                 # Dockerfiles, arquivos compose e sidecars
│   ├── docker-compose.yaml
│   ├── Dockerfile
│   ├── piper/
│   ├── whisper/
│   ├── omnivoice/
│   └── chromadb-viz/
├── docs/                   # Documentação complementar
├── scripts/                # Teste de fumaça de voz
├── tests/                  # Testes automatizados
├── requirements-local-embeddings.txt # Dependências opcionais de embeddings locais
├── AGENTS.md               # Guia para agentes de código
└── test.sh                 # Execução dos testes em Docker
```

## Requisitos

- Python 3.10 a 3.12 (a imagem Docker usa 3.11)
- FFmpeg no `PATH`, para reprodução de áudio
- Docker e Docker Compose 2.24 ou superior, para deploy e para `./test.sh`
- Conta Discord com permissões para criar bots
- Token de bot do Discord

## Instalação

1. Crie um ambiente virtual:
```bash
python -m venv .venv
```

2. Ative o ambiente virtual:

- Windows: `.venv\Scripts\activate`
- Linux/Mac: `source .venv/bin/activate`

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

Para usar memória com embeddings locais, instale também `pip install -r requirements-local-embeddings.txt`.

## Configuração do Bot Discord

1. Acesse https://discord.com/developers/applications
2. Crie uma nova aplicação ou selecione uma existente
3. Vá para a seção "Bot" e crie um bot
4. Copie o token do bot (você precisará dele)
5. Em "Privileged Gateway Intents", habilite:

   - MESSAGE CONTENT INTENT (necessário para ler conteúdo das mensagens)

6. Convide o bot para seu servidor Discord:

   - Vá para a seção "OAuth2" > "URL Generator"
   - Selecione escopo: `bot`
   - Selecione permissões: `View Channels`, `Send Messages`, `Read Message History`, `Connect` e `Speak`
   - Use a URL gerada para convidar o bot

## Configuração

Copie o arquivo de exemplo para `.env` na raiz do projeto:

```bash
cp .env.example .env
```

Defina `DISCORD_BOT_TOKEN`, escolha os provedores e preencha as chaves correspondentes. Apague os valores de exemplo das chaves que não for usar: fora do fallback da xAI, um valor como `your_openai_api_key_here` é tratado como chave real.

Exemplo com xAI em todas as etapas:

```env
DISCORD_BOT_TOKEN=seu_token_aqui
XAI_API_KEY=sua_api_key_aqui
MODEL_PROVIDER=xai
WHISPER_PROVIDER=xai
TTS_PROVIDER=xai
```

A lista completa está em [Variáveis de Ambiente](#variáveis-de-ambiente).

## Provedores

Cada etapa é escolhida de forma independente:

| Etapa | Variável | Opções | Padrão |
|-------|----------|--------|--------|
| Chat | `MODEL_PROVIDER` | `xai`, `zhipu`, `openai`, `gemini` | `zhipu` |
| Transcrição (STT) | `WHISPER_PROVIDER` | `xai`, `openai-api`, `openai`, `sidecar`, `zhipu` | `sidecar` em produção. Fora dela, `openai-api` se `OPENAI_API_KEY` estiver definida, senão `sidecar` |
| Síntese de voz (TTS) | `TTS_PROVIDER` | `xai`, `piper`, `elevenlabs`, `omnivoice` | `elevenlabs` |
| Sidecar Whisper | `WHISPER_SIDECAR_PROVIDER` | `local`, `openai-api` | `local` |
| Embeddings | `EMBEDDING_PROVIDER` | `sentence_transformers`, `openai` | `sentence_transformers` (exige dependências opcionais) |

As respostas faladas no modo de escuta e o aviso ao entrar no canal só funcionam com `TTS_PROVIDER=xai` ou `piper`.

### xAI (Grok)

Uma única chave atende chat, transcrição e síntese de voz. Os três seletores aceitam `xai` ou o alias `grok`.

1. Acesse https://console.x.ai/ e crie uma API key
2. Defina `XAI_API_KEY` e use `xai` nas etapas desejadas

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `XAI_API_KEY` | — | Chave da API xAI |
| `XAI_BASE_URL` | `https://api.x.ai/v1` | URL base da API |
| `XAI_MODEL` | `grok-4.3` | Modelo de chat |
| `XAI_STT_MODEL` | `grok-voice-transcribe-2.0` | Modelo de transcrição |
| `XAI_STT_EXTRA_KEYTERMS` | vazio | Termos extras, separados por vírgula, que a transcrição deve favorecer (ex.: `Legião Urbana,Spotify`). Somam-se a `Tangerina` e aos comandos de voz. Limite de 100 termos no total, com até 50 caracteres cada |
| `XAI_TTS_VOICE` | `eve` | Voz da síntese, sempre em `pt-BR` |

A transcrição da xAI também usa `WHISPER_LANGUAGE` e `WHISPER_TRANSCRIPTION_TIMEOUT`.

**Fallback:** o bot recorre a outros provedores em dois casos:

- **Sem chave:** se a xAI estiver selecionada e `XAI_API_KEY` estiver ausente, vazia ou com valor de exemplo, o bot troca de provedor na inicialização.
- **Falha durante o uso:** se uma chamada à xAI falhar (timeout, limite de requisições, créditos esgotados, erro de autenticação etc.), apenas aquele pedido vai para o provedor alternativo. O pedido seguinte tenta a xAI de novo.

| Etapa | Provedor alternativo | Requisito |
|-------|----------------------|-----------|
| Transcrição | Sidecar Whisper | `whisper-asr` em execução |
| Síntese de voz | Piper | `piper-tts` em execução e `PIPER_API_URL` (já definido em produção) |
| Chat | zhipu, gemini e openai, nessa ordem | Chave válida de pelo menos um deles |

No chat, o provedor alternativo continua o mesmo pedido sem repetir ações já executadas. Sem chave da xAI e sem outro provedor, o bot responde que falta configurar uma chave de API. O motivo de cada troca aparece em `fallback_reason` nos logs `[voice-perf]` ([docs/voice-perf.md](docs/voice-perf.md)).

### ZhipuAI GLM (padrão para chat)

1. Acesse https://open.bigmodel.cn/ e crie uma conta
2. Obtenha sua API Key
3. Configure no arquivo `.env`:
   ```env
   MODEL_PROVIDER=zhipu
   ZHIPU_API_KEY=sua_api_key_aqui
   ```

**Modelos utilizados:** GLM-4 Plus (padrão), com fallback para GLM-4 Flash, GLM-3 Turbo e GLM-4.

A mesma chave atende a transcrição com `WHISPER_PROVIDER=zhipu` (modelo `glm-asr-2512`). Falas com mais de 30 s são divididas em partes. Um valor desconhecido em `WHISPER_PROVIDER` também usa esse provedor.

### OpenAI

1. Acesse https://platform.openai.com/ e crie uma conta
2. Obtenha sua API Key
3. Configure no arquivo `.env`:
   ```env
   MODEL_PROVIDER=openai
   OPENAI_API_KEY=sua_api_key_aqui
   OPENAI_MODEL=gpt-4o-mini
   ```

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `OPENAI_API_KEY` | — | Chave usada no chat, na transcrição com `openai-api` e nos embeddings |
| `OPENAI_MODEL` | `gpt-4o-mini` | Modelo de chat |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Modelo de embeddings com `EMBEDDING_PROVIDER=openai` |

`WHISPER_PROVIDER=openai-api` transcreve pela API da OpenAI (`whisper-1`). Não há TTS da OpenAI.

### Google Gemini

1. Acesse https://aistudio.google.com/ e crie uma conta
2. Obtenha sua API Key
3. Configure no arquivo `.env`:
   ```env
   MODEL_PROVIDER=gemini
   GEMINI_API_KEY=sua_api_key_aqui
   ```

**Modelos utilizados:** Gemini 2.5 Flash Lite (padrão), com fallback para Gemini 2.0 Flash Exp. O Gemini atende apenas o chat.

### Whisper (transcrição)

Há três formas de usar o Whisper:

- `WHISPER_PROVIDER=sidecar`: serviço HTTP separado (`whisper-asr`). Forma recomendada para transcrição local.
- `WHISPER_PROVIDER=openai-api`: API da OpenAI (`whisper-1`), chamada direto pelo bot.
- `WHISPER_PROVIDER=openai`: Whisper `medium` dentro do processo do bot. Exige o pacote `openai-whisper`, que não está em `requirements.txt`.

O sidecar `whisper-asr` sobe junto com o stack de produção. Para executá-lo separadamente, depois de criar a rede `tangerina-network`:

```bash
docker compose -f deploy/whisper/docker-compose.yml up -d --build
curl http://localhost:5002/health
```

Por padrão o sidecar usa o Whisper local, mesmo com `OPENAI_API_KEY` definida. Para usar a API da OpenAI, defina `WHISPER_SIDECAR_PROVIDER=openai-api`. O campo `provider` em `/health` mostra qual está ativo.

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `WHISPER_SIDECAR_PROVIDER` | `local` | Backend do sidecar: `local` ou `openai-api` (exige `OPENAI_API_KEY`). Um valor inválido impede o sidecar de iniciar |
| `WHISPER_API_URL` | `http://whisper-asr:5002` | URL do sidecar. Fora do Docker, use `http://localhost:5002` |
| `WHISPER_LANGUAGE` | `pt` | Idioma da transcrição |
| `WHISPER_TRANSCRIPTION_TIMEOUT` | `30` | Timeout em segundos |
| `WHISPER_MODEL` | `base` | Modelo local do sidecar |
| `WHISPER_INITIAL_PROMPT` | prompt embutido | Prompt para trechos a partir de 4 s |
| `WHISPER_SHORT_INITIAL_PROMPT` | `Transcreva em português brasileiro.` | Prompt para trechos abaixo de 2,5 s |
| `WHISPER_SHORT_CLIP_MAX_SEC` | `2.5` | Limite do prompt curto |
| `WHISPER_LONG_CLIP_MIN_SEC` | `4.0` | Início do prompt completo |
| `WHISPER_PROMPT_OVERLAP_REJECT` | `0.55` | Limiar para descartar transcrições parecidas com o prompt |
| `WHISPER_CPU_LIMIT` | `3` | Núcleos de CPU disponíveis para o sidecar em produção. Reduza em máquinas com menos de 3 núcleos |
| `WHISPER_MEM_LIMIT` | `3g` | Limite de memória do container |
| `WHISPER_MEM_RESERVATION` | `2g` | Reserva de memória do container |

Com `docker-compose.prod.yaml`, todas essas variáveis vêm do `.env` da raiz. Ao usar `deploy/whisper/docker-compose.yml` diretamente, passe `--env-file .env` para que `WHISPER_MODEL`, `WHISPER_LANGUAGE` e os limites de memória sejam lidos.

Para usar `WHISPER_PROVIDER=openai` no Docker, construa a imagem com o build arg:

```bash
docker compose -f docker-compose.prod.yaml build --build-arg WHISPER_PROVIDER=openai tangerina-bot
docker compose -f docker-compose.prod.yaml up -d tangerina-bot
```

### Piper TTS

TTS local e gratuito, sem chave de API.

#### Sidecar Docker (recomendado)

```env
TTS_PROVIDER=piper
```

```bash
docker compose -f docker-compose.prod.yaml up -d --build piper-tts tangerina-bot
curl http://localhost:5001/health
```

`docker-compose.prod.yaml` já define `PIPER_API_URL=http://piper-tts:5001`. Ao usar `deploy/docker-compose.yaml` diretamente, defina essa variável no `.env`, porque a imagem do bot não inclui o Piper. O sidecar baixa a voz `pt_BR-faber-medium` na primeira execução.

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `PIPER_API_URL` | — | URL do sidecar. Vazio, fora de produção, usa o executável local |
| `PIPER_MODEL_PATH` | `pt_BR-faber-medium.onnx` | Caminho do modelo de voz |
| `PIPER_BIN` | detecção automática | Executável do Piper no modo local |

#### Instalação local

1. Instale o Piper:
   ```bash
   pip install piper-tts
   ```

2. Baixe um modelo de voz em português:
   ```bash
   mkdir -p ~/.piper/models
   cd ~/.piper/models
   wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx
   wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx.json
   ```

3. Configure `TTS_PROVIDER=piper` no `.env`. Se o executável estiver no ambiente virtual, informe o caminho em `PIPER_BIN`.

### ElevenLabs TTS

```env
TTS_PROVIDER=elevenlabs
ELEVEN_API_KEY=sua_api_key_aqui
```

### OmniVoice TTS

OmniVoice é um TTS local multilíngue (600+ idiomas) com design de voz fixo. Recomendado para GPUs com 6 GB VRAM usando quantização INT8.

#### Sidecar Docker

```bash
docker compose -f docker-compose.prod.yaml --profile omnivoice up -d omnivoice-tts
docker compose -f docker-compose.prod.yaml logs -f omnivoice-tts
```

Aguarde o health check em `http://localhost:5003/health` (primeira execução baixa o modelo e quantiza para INT8).

#### Variáveis

No `.env` do bot:

```env
TTS_PROVIDER=omnivoice
OMNIVOICE_API_URL=http://omnivoice-tts:5003
OMNIVOICE_TIMEOUT=90
```

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `OMNIVOICE_API_URL` | — | URL do sidecar HTTP |
| `OMNIVOICE_TIMEOUT` | `90` | Timeout das requisições TTS |
| `OMNIVOICE_INSTRUCT` | `female, portuguese accent` | Voz fixa (voice design), lida pelo sidecar |
| `OMNIVOICE_PRECISION` | `int8` | `int8` (6 GB VRAM), `int4` ou `fp16` (8 GB+), lida pelo sidecar |

Com `docker-compose.prod.yaml`, as variáveis do sidecar também vêm do `.env` da raiz.

#### Teste rápido do sidecar

```bash
curl http://localhost:5003/health
curl -X POST http://localhost:5003/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Olá, este é um teste."}' \
  -o test.wav
```

**Pré-requisitos:** Docker, ~10 GB de disco, GPU NVIDIA opcional (recomendada). Para GPU, instale [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

### Spotify (Opcional)

Para habilitar a integração com Spotify:

1. Acesse https://developer.spotify.com/dashboard
2. Faça login com sua conta Spotify
3. Clique em "Create app"
4. Preencha:
   - App name: Tangerina Music Bot (ou qualquer nome)
   - App description: Bot de música para Discord
   - Redirect URI: Deixe vazio ou use `http://localhost` (não será usado)
5. Aceite os termos e clique em "Create"
6. Copie o "Client ID" e "Client Secret"
7. Adicione ao arquivo `.env`:
   ```
   SPOTIFY_CLIENT_ID=seu_client_id_aqui
   SPOTIFY_CLIENT_SECRET=seu_client_secret_aqui
   ```

**Nota**: A integração do Spotify usa Client Credentials Flow, que não requer redirect URI ou autenticação do usuário. Funciona perfeitamente para bots!

## Variáveis de Ambiente

As variáveis de cada provedor estão na seção [Provedores](#provedores). As demais:

### Gerais

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `DISCORD_BOT_TOKEN` | — | Token do bot do Discord (obrigatório) |
| `LOG_LEVEL` | `INFO` | Nível de log |
| `TANGERINA_BIND_ADDRESS` | `127.0.0.1` | Endereço do host em que o Docker publica as portas |
| `SPOTIFY_CLIENT_ID` | — | Client ID do Spotify Developer App |
| `SPOTIFY_CLIENT_SECRET` | — | Client Secret do Spotify Developer App |
| `TAVILY_API_KEY` | — | Chave da API Tavily para busca na web |
| `WEB_SEARCH_ENABLED` | `true` | Habilita a busca na web quando há chave Tavily |

### Voz

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `VOICE_END_SILENCE_SEC` | `0.7` | Silêncio em segundos que encerra uma fala. Valores maiores toleram pausas mais longas, mas atrasam a resposta |
| `VOICE_JOIN_READY_PHRASE` | `Tangerina pronta.` | Frase falada ao entrar no canal. Vazio desativa |
| `VOICE_STT_WARMUP_SEC` | `1.5` | Segundos ignorando áudio após entrar no canal |
| `VOICE_RECONNECT_DEBOUNCE_SEC` | `10` | Intervalo mínimo entre reconexões de voz |
| `VOICE_CRYPTO_ERROR_BURST` | `8` | Erros de criptografia em 10 s que disparam a recuperação |
| `VOICE_CRYPTO_RECONNECT_DEBOUNCE_SEC` | `15` | Intervalo mínimo entre recuperações por erro de criptografia |

### Memória (ChromaDB)

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `MEMORY_ENABLED` | `false` | Habilita memória de longo prazo |
| `CHROMADB_PATH` | `./data/chromadb` | Caminho dos dados do ChromaDB |
| `CHROMADB_COLLECTION_NAME` | `tangerina_memory` | Nome da coleção |
| `EMBEDDING_PROVIDER` | `sentence_transformers` | `sentence_transformers` ou `openai` |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Modelo de embedding OpenAI |
| `INSTALL_LOCAL_EMBEDDINGS` | `false` | Build arg do Docker. `true` inclui as dependências de embeddings locais na imagem do bot |
| `SENTENCE_TRANSFORMER_MODEL` | `all-MiniLM-L6-v2` | Modelo SentenceTransformer |
| `MAX_RETRIEVAL_RESULTS` | `10` | Número máximo de memórias a recuperar |
| `MEMORY_SIMILARITY_THRESHOLD` | `0.3` | Limiar de similaridade (limitado a `0.4`) |
| `MEMORY_RETENTION_DAYS` | `30` | Dias de retenção de memórias |
| `RECENT_MEMORY_BUFFER_SIZE` | `3` | Interações recentes mantidas em memória |

O ChromaDB vem sempre instalado. Os embeddings locais (`sentence_transformers`) são opcionais:

- Docker: defina `INSTALL_LOCAL_EMBEDDINGS=true` no `.env` e reconstrua com `docker compose -f docker-compose.prod.yaml up -d --build tangerina-bot`. A imagem passa de cerca de 1,5 GB para cerca de 3 GB.
- Local: `pip install -r requirements-local-embeddings.txt`

Sem essas dependências, o bot inicia com a memória desativada e registra um erro. Com `EMBEDDING_PROVIDER=openai`, mantenha `false`.

## Uso

1. Inicie o bot:
```bash
python app.py
```

2. O bot se conectará ao Discord e começará a escutar mensagens em todos os canais.

3. Chame o bot escrevendo "tangerina" na mensagem, mencionando-o ou enviando uma DM. Por exemplo: `Tangerina, entra no canal de voz`.

4. O bot processa mensagens usando o provedor de IA configurado (via `MODEL_PROVIDER`) com chamada de funções, permitindo ações inteligentes como:
   - Controle de música (YouTube, Spotify)
   - Síntese de voz (TTS)
   - Gerenciamento de canais de voz
   - Respostas contextuais inteligentes

### Funcionalidades do Chatbot

Independente do provedor escolhido, o chatbot oferece:
- Respostas inteligentes em português brasileiro
- Integração com comandos de música e voz via chamada de funções
- Persona personalizada da Tangerina (carregada de `tangerina_persona.txt`)
- Contexto de conversa mantido quando `MEMORY_ENABLED=true`
- Decisão automática de ações baseada no contexto

**Importante:** Em canais de texto, o bot envia a resposta diretamente no mesmo canal quando o modelo retorna texto voltado ao usuário. Ações sem texto de resposta permanecem silenciosas.

## Funcionalidades de IA com Chamada de Funções

O bot utiliza o provedor de IA configurado (xAI Grok, ZhipuAI GLM, OpenAI GPT ou Google Gemini) como motor de processamento principal, com acesso a 16 ferramentas:

### Ferramentas Disponíveis

1. **GET_Canais** - Lista canais do servidor
2. **GET_UserVoiceChannel** - Encontra canal de voz do usuário
3. **SEND_Mensagem** - Envia mensagem em outro canal do mesmo servidor, desde que o usuário possa escrever nele
4. **EnterChannel** - Entra no canal de voz do usuário
5. **LeaveChannel** - Sai do canal de voz
6. **MusicPlay** - Toca música do YouTube/Spotify
7. **MusicStop** - Para música e limpa fila
8. **MusicSkip** - Pula música atual
9. **MusicPause** - Pausa música
10. **MusicResume** - Retoma música
11. **MusicVolume** - Ajusta volume (0-100)
12. **GET_MusicQueue** - Mostra fila de músicas
13. **MusicSpotifyPlay** - Toca Spotify específico
14. **MusicLeave** - Sai do canal e limpa recursos
15. **TTSSpeak** - Síntese de voz via xAI, ElevenLabs, Piper ou OmniVoice
16. **WebSearch** - Pesquisa na web via Tavily para obter informações atualizadas

O modelo de IA decide automaticamente quais ferramentas usar baseado no contexto da mensagem do usuário.

O servidor e o usuário de cada ferramenta são sempre os da mensagem que acionou o bot. `EnterChannel`, `MusicPlay`, `MusicSpotifyPlay` e `TTSSpeak` usam o canal de voz em que o usuário está e falham se ele não estiver em um. Em DMs, apenas `WebSearch` funciona. Mensagens enviadas pelo bot não notificam `@everyone`, `@here` nem cargos.

## Comandos de Voz

O bot Tangerina escuta comandos de voz em canais de voz do Discord.

### Como Usar

1. Entre em um canal de voz do Discord
2. Chame o bot por texto, por exemplo `Tangerina, entra no canal de voz`, ou use `POST /enter-channel`
3. Aguarde o aviso "Tangerina pronta."
4. Fale seu comando naturalmente em português
5. O bot transcreverá sua fala e executará o comando

### Palavra de Ativação

O bot reconhece "tangerina" na transcrição de qualquer provedor de STT. Variações próximas, como "Tanjerina" ou "tange rina", também são aceitas. Variações mais distantes, como "Angelina", só valem no início da fala ou logo após uma saudação ("oi", "olá", "ei").

### Modo de Escuta (Listening Mode)

O modo de escuta é ativado ao dizer apenas "tangerina":

1. O bot:
   - Reduz o volume da música para 20% automaticamente
   - Toca um aviso sonoro ascendente
   - Entra em modo de escuta por 5 segundos

2. Durante o modo de escuta, você pode:
   - Fazer perguntas ao chatbot
   - Cancelar o modo de escuta usando palavras-chave: 'cancel', 'cancelar', 'stop', 'parar', 'nevermind', 'esquece'

3. Quando você termina de falar, o bot toca um aviso sonoro descendente, restaura o volume e envia a pergunta ao chatbot. A resposta sai por texto e por voz.

4. Após 5 segundos sem interação (o bot espera se você já estiver falando), o volume é restaurado e o modo de escuta é desativado, sem aviso sonoro.

**Nota:** O modo de escuta requer que haja música tocando e que o volume possa ser ajustado.

### Comandos de Voz Suportados

Os comandos de música funcionam com ou sem "tangerina" antes:

- "toca [música]" ou "play [música]" → tocar música
- "toca spotify:track:..." ou "play spotify:playlist:..." → tocar do Spotify
- "para" ou "stop" → parar música
- "pula" ou "skip" → pular música
- "pausa" ou "pause" → pausar
- "continua" ou "resume" → retomar
- "volume [0-100]" → ajustar volume
- "fila" ou "queue" → mostrar fila
- "sai" ou "leave" → sair do canal de voz

Para conversar com o chatbot, diga "tangerina", espere o aviso sonoro e então faça a pergunta.

### Requisitos de Voz

- Bot deve estar no mesmo canal de voz
- Provedor de transcrição configurado em `WHISPER_PROVIDER`
- `TTS_PROVIDER=xai` ou `piper` para respostas faladas
- Um canal de texto em que o bot possa enviar mensagens
- Microfone funcionando e sem ruído excessivo

### Notas

- O bot continua ouvindo depois que a música para, é pulada ou é interrompida por uma resposta falada
- O bot captura a fala inteira e a processa quando você para de falar. Áudio contínuo por mais de 60 s é dividido em um ponto silencioso
- As confirmações dos comandos de música são enviadas no primeiro canal de texto disponível
- Múltiplos usuários podem usar comandos de voz no mesmo canal. As transcrições são feitas uma por vez

### Logs de Desempenho de Voz

Cada etapa de voz grava uma linha `[voice-perf]` com provedor, modelo, latência, fallback e erro. As etapas de um mesmo pedido compartilham o `utterance_id`. O campo `model` mostra o modelo que de fato atendeu o pedido, informado pelos sidecars Whisper e Piper no cabeçalho `X-Voice-Model`. Detalhes em [docs/voice-perf.md](docs/voice-perf.md).

```bash
docker compose -f docker-compose.prod.yaml logs -f tangerina-bot | grep '\[voice-perf\]'
docker compose -f docker-compose.prod.yaml logs tangerina-bot | grep '\[voice-perf\]' | grep 'ok=false'
```

## Arquivo de Persona

O bot utiliza um arquivo de persona personalizado para definir o comportamento e personalidade da Tangerina. O arquivo é ignorado pelo Git.

**Localização:**
- Em execução local: `chatbot/tangerina_persona.txt`
- Em Docker: `tangerina_persona.txt` na raiz do projeto, montado em `/app/chatbot/tangerina_persona.txt`

**Formato:**
O arquivo deve conter texto em português brasileiro descrevendo a personalidade, estilo de comunicação e características da Tangerina.

**Fallback:**
Se o arquivo não for encontrado ou estiver vazio, o bot utilizará uma persona padrão embutida no código.

**Importante:** Crie o arquivo com conteúdo antes de iniciar o Docker. Se ele não existir, o Docker cria um diretório com esse nome.

## Deploy com Docker

### Arquivos Compose

| Arquivo | Uso |
|---------|-----|
| `docker-compose.prod.yaml` | Stack de produção (recomendado), no projeto `tangerina` |
| `deploy/docker-compose.yaml` | Definições base do bot, Piper, OmniVoice e visualizador do ChromaDB |
| `deploy/whisper/docker-compose.yml` | Definição base do sidecar Whisper. Sozinho, exige a rede `tangerina-network` |
| `deploy/docker-compose.test.yml` | Stack de testes isolado, usado por `./test.sh` |
| `deploy/piper/docker-compose.yml`, `deploy/omnivoice/docker-compose.yml` | Variantes avulsas cujo contexto de build não corresponde aos Dockerfiles. Use os arquivos acima |

### Serviços

| Serviço | Porta | Função | Em produção | Health check |
|---------|-------|--------|-------------|--------------|
| `tangerina-bot` | 5000 | Bot do Discord e API REST | Sempre | `/health` |
| `piper-tts` | 5001 | Síntese de voz local | Sempre | `/health` |
| `whisper-asr` | 5002 | Transcrição | Sempre | `/health` |
| `omnivoice-tts` | 5003 | Síntese de voz OmniVoice, GPU NVIDIA opcional | `--profile omnivoice` | `/health` |
| `chromadb-viz` | 8501 | Visualizador da memória ChromaDB | `--profile chromadb-viz` | `/_stcore/health` |

Piper e Whisper ficam ativos mesmo com a xAI selecionada, para servir de fallback.

As portas são publicadas apenas em `127.0.0.1`. Como os serviços não têm autenticação, mantenha esse padrão em servidores expostos à internet e use um túnel SSH para acesso remoto (`ssh -L 5000:127.0.0.1:5000 usuario@host`). `TANGERINA_BIND_ADDRESS` altera esse endereço.

### Pré-requisitos

1. Docker e Docker Compose 2.24 ou superior
2. Arquivo `.env` configurado na raiz do projeto
3. Arquivo `tangerina_persona.txt` na raiz do projeto

### Iniciar

Execute na raiz do projeto. O guia completo está em [docs/production-deploy.md](docs/production-deploy.md).

```bash
docker compose -f docker-compose.prod.yaml config --quiet
docker compose -f docker-compose.prod.yaml up -d --build --wait
```

Para dispensar o `-f`, adicione `COMPOSE_FILE=docker-compose.prod.yaml` ao `.env`. Evite `docker compose config` sem `--quiet`, pois ele imprime os segredos do `.env`.

### Verificar Status

```bash
docker compose -f docker-compose.prod.yaml ps
docker compose -f docker-compose.prod.yaml logs -f tangerina-bot piper-tts whisper-asr
curl http://127.0.0.1:5000/health
```

### Atualizar e Reconstruir Serviços

O código fica dentro das imagens. Depois de atualizar o repositório, reconstrua os serviços afetados:

| Arquivos alterados | Serviço a reconstruir |
|--------------------|-----------------------|
| `app.py`, `flask_routes.py`, `chatbot/`, `requirements.txt`, `requirements-local-embeddings.txt`, `deploy/Dockerfile`, `INSTALL_LOCAL_EMBEDDINGS` | `tangerina-bot` |
| `features/`, `deploy/install-cpu-torch.sh` | `tangerina-bot` e `whisper-asr` |
| `deploy/whisper/` | `whisper-asr` |
| `deploy/piper/` | `piper-tts` |
| `deploy/omnivoice/` | `omnivoice-tts` |
| `deploy/sanitize_text.py` | `piper-tts` e `omnivoice-tts` |
| `deploy/chromadb-viz/` | `chromadb-viz` |
| Documentação e testes | Nenhum |

```bash
git pull
docker compose -f docker-compose.prod.yaml up -d --build --wait
docker compose -f docker-compose.prod.yaml up -d --build tangerina-bot   # um único serviço
```

Mudanças no `.env` ou no compose não exigem rebuild, apenas recriar o container com `up -d <serviço>`. Para o arquivo de persona, use `up -d --force-recreate tangerina-bot`. `docker compose restart` não aplica mudanças de código nem do `.env`.

### Imagens

As imagens do bot (cerca de 1,5 GB) e do Whisper (cerca de 2,3 GB) usam build em múltiplos estágios e PyTorch somente para CPU. O `.dockerignore` funciona como lista de permissões: só entram no build os caminhos liberados nele. Um novo diretório na raiz usado por um Dockerfile precisa ser adicionado ali.

### Variáveis de Ambiente no Docker

Com `docker-compose.prod.yaml`, coloque todas as variáveis no `.env` da raiz. Deixe `WHISPER_API_URL` e `PIPER_API_URL` sem valor para usar os sidecars do stack. Um endereço `localhost` apontaria para o próprio container do bot.

Ao usar os arquivos de `deploy/` diretamente, as variáveis declaradas em `environment`, como `LOG_LEVEL` e `WHISPER_API_URL`, e `TANGERINA_BIND_ADDRESS` são lidas do shell. Para lê-las do `.env` da raiz:

```bash
cd deploy
docker compose --env-file ../.env up -d tangerina-bot
```

### Volumes

- `tangerina_persona.txt` - Arquivo de persona (somente leitura)
- `logs/` - Montado em `/app/logs`. Os logs do bot saem em `docker compose logs`
- `tangerina-piper-models` - Modelos Piper TTS (gerenciado pelo Docker)
- `tangerina-omnivoice-cache` - Cache OmniVoice / HuggingFace (gerenciado pelo Docker)
- `tangerina-chromadb-data` - Dados do ChromaDB, compartilhado com `chromadb-viz`
- `deploy/whisper/cache` - Cache dos modelos Whisper

### Rede

Todos os serviços estão conectados à rede `tangerina-network`, permitindo comunicação entre eles.

### Voice smoke (sem Discord)

Para validar TTS + STT (Piper/Whisper e rotas Flask `/tts/preview`, `/stt/transcribe`) sem entrar em canal de voz, veja [docs/voice-smoke.md](docs/voice-smoke.md) e execute `scripts/smoke_voice_roundtrip.sh` no próprio host.

## Testes

O projeto inclui uma suíte de testes automatizada com pytest, organizada em testes unitários e de integração, com cobertura de código exigida de pelo menos 70%.

### Executando em Docker

Use o script `test.sh` na raiz do projeto. Ele usa `docker compose` com `deploy/docker-compose.test.yml`, em um projeto separado chamado `tangerina-test`, e o estágio `test` de `deploy/Dockerfile`. Os alvos do `Makefile` chamam o mesmo script.

```bash
./test.sh [comando]
```

- `all` (padrão) - Executa todos os testes com cobertura
- `unit` - Executa apenas testes unitários (rápido)
- `integration` - Executa apenas testes de integração
- `watch` - Executa testes em modo fail-fast (não é file-watching, apenas pytest com `-f`)
- `coverage` - Executa testes e abre o relatório HTML de cobertura
- `build` - Constrói a imagem Docker de testes
- `clean` - Remove artefatos de teste e limpa containers Docker

### Executando sem Docker

```bash
pip install -r requirements.txt -r requirements-test.txt
pytest tests/unit -m unit
pytest tests/ --cov=chatbot --cov=features --cov=flask_routes --cov-fail-under=70
```

### Cobertura de Código

- **Requisito mínimo:** 70% de cobertura de linha para `chatbot`, `features` e `flask_routes`, com as exclusões de `.coveragerc`
- **CI:** GitHub Actions (`.github/workflows/test.yml`) roda a suíte completa em Python 3.10, 3.11 e 3.12. Os checks `Test Results` falham quando algum teste falha, e o job `compose` valida os arquivos compose de produção e de testes
- **Local:** `./test.sh all` e `./test.sh coverage` também falham se a cobertura estiver abaixo de 70%
- **Relatório HTML:** Gerado em `htmlcov/index.html` após executar `./test.sh coverage`

### Estrutura de Testes

- **Testes unitários:** `tests/unit/` - Testes de lógica com mocks
- **Testes de integração:** `tests/integration/` - Testes das rotas Flask e do ChromaDB

### Marcadores pytest

- `@pytest.mark.unit` - Testes unitários. `./test.sh unit` ignora testes sem esse marcador
- `@pytest.mark.integration` - Testes de integração
- `@pytest.mark.chromadb` - Testes que usam ChromaDB
- `@pytest.mark.slow` - Testes lentos
- `@pytest.mark.retry` - Testes de novas tentativas
- `@pytest.mark.rate_limit` - Testes de limite de requisições

## Regra de Engenharia

> Faça o que é difícil e certo. Rejeite gambiarras, encare a dificuldade e corrija a causa raiz. Cache, timeouts, limites e tetos são muletas até o código ficar rápido. Vá até os limites da física. Em caminhos críticos e em escala, nunca aceite o primeiro resultado que funciona. Calcule os limites do hardware em largura de banda, ciclos, núcleos ou tempo de quadro, itere com afinco até chegar perto deles e mantenha apenas ganhos medidos. Mantenha simples as correções de bugs fora do caminho crítico.

As convenções para contribuir com o código estão em [AGENTS.md](AGENTS.md).

## Solução de Problemas

### Bot não se conecta

- Verifique se o token do bot está correto
- Verifique se o bot foi convidado para o servidor
- Verifique se as intents necessárias estão habilitadas

### Mensagens não são processadas

- Verifique se a variável `MODEL_PROVIDER` está configurada corretamente
- Verifique se a API key correspondente ao provedor está configurada (`XAI_API_KEY`, `ZHIPU_API_KEY`, `OPENAI_API_KEY` ou `GEMINI_API_KEY`)
- Verifique os logs para erros
- Verifique se o bot tem permissões para ler e enviar mensagens no canal

### Bot não lê conteúdo das mensagens

- Certifique-se de que MESSAGE CONTENT INTENT está habilitado nas configurações do bot

### Bot não responde à voz

- Procure `DAVE decryption active on voice receive` e `Voice receive stats` nos logs. `dave_failed` e `decode_failed` devem ficar em zero
- `Empty transcript` indica que o provedor de STT não reconheceu fala
- Procure linhas `[voice-perf]` com `ok=false` ou `fallback=true`
- Com `WHISPER_PROVIDER=sidecar` ou `xai`, confirme que `whisper-asr` está no ar

### Bot não fala

- Confirme `TTS_PROVIDER=xai` ou `piper`
- Com Piper no Docker, confirme `PIPER_API_URL=http://piper-tts:5001`

### Memória desativada

- Se o log mostrar `Local embeddings are not installed`, reconstrua com `INSTALL_LOCAL_EMBEDDINGS=true` ou use `EMBEDDING_PROVIDER=openai`

### Erro: "PyNaCl library needed in order to use voice"

Este erro ocorre quando o bot tenta entrar em um canal de voz, mas a biblioteca PyNaCl não está instalada.

**Solução:**

1. Instale o PyNaCl:
```bash
pip install PyNaCl
```

2. Se estiver no Windows e encontrar problemas ao instalar PyNaCl:

   - Certifique-se de ter o Microsoft Visual C++ Build Tools instalado
   - Tente instalar apenas binários pré-compilados:
   ```bash
   pip install --only-binary=all PyNaCl
   ```

3. Reinicie o bot após a instalação

**Nota:** O PyNaCl é necessário para funcionalidades de voz no Discord. Certifique-se de que está listado no `requirements.txt` e foi instalado corretamente.

## API REST Endpoints

O bot expõe uma API REST na porta 5000 para controle via HTTP. A API não tem autenticação, então mantenha essa porta fora da internet pública.

### Base URL
```
http://localhost:5000
```

### Health Check

#### GET /health
**Sem corpo de requisição**

**Resposta:**
```json
{
  "status": "ok",
  "bot_ready": true
}
```

### Gerenciamento de Canais de Voz

#### POST /enter-channel
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678,
  "channel_id": 987654321098765432
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "guild_id": 123456789012345678,
  "channel_id": 987654321098765432,
  "channel_name": "General"
}
```

#### POST /leave-channel
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "guild_id": 123456789012345678
}
```

#### GET /user/voice-channel
**Parâmetros de Query:**
- `guild_id` (obrigatório): Inteiro - ID do servidor Discord
- `user_id` (obrigatório): Inteiro - ID do usuário Discord

**Exemplo de Requisição:**
```
GET /user/voice-channel?guild_id=123456789012345678&user_id=987654321098765432
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "user_id": 987654321098765432,
  "channel_id": 111222333444555666,
  "channel_name": "General"
}
```

**Resposta (Usuário não encontrado):**
```json
{
  "success": false,
  "error": "User not found in any voice channel"
}
```

### Endpoints de Música

#### POST /music/play
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678,
  "channel_id": 987654321098765432,
  "query": "Never Gonna Give You Up"
}
```

**Resposta (Sucesso - Tocando Agora):**
```json
{
  "success": true,
  "song": {
    "title": "Rick Astley - Never Gonna Give You Up",
    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "id": "dQw4w9WgXcQ",
    "duration": 213
  },
  "queued": false,
  "message": "Now playing: Rick Astley - Never Gonna Give You Up"
}
```

**Resposta (Sucesso - Na Fila):**
```json
{
  "success": true,
  "song": {
    "title": "Rick Astley - Never Gonna Give You Up",
    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "id": "dQw4w9WgXcQ",
    "duration": 213
  },
  "queued": true,
  "message": "Added 'Rick Astley - Never Gonna Give You Up' to queue"
}
```

#### POST /music/stop
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "message": "Music stopped and queue cleared"
}
```

#### POST /music/skip
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "message": "Skipped current song"
}
```

#### POST /music/pause
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "message": "Music paused"
}
```

#### POST /music/resume
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "message": "Music resumed"
}
```

#### POST /music/volume
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678,
  "volume": 75
}
```

**Nota:** `volume` deve ser um inteiro entre 0 e 100.

**Resposta (Sucesso):**
```json
{
  "success": true,
  "volume": 75,
  "message": "Volume set to 75%"
}
```

#### GET /music/queue
**Parâmetros de Query:**
- `guild_id` (obrigatório): Inteiro - ID do servidor Discord

**Exemplo de Requisição:**
```
GET /music/queue?guild_id=123456789012345678
```

**Resposta (Sucesso):**
```json
{
  "queue": [
    {
      "title": "Música 1",
      "url": "https://www.youtube.com/watch?v=...",
      "id": "...",
      "duration": 180
    },
    {
      "title": "Música 2",
      "url": "https://www.youtube.com/watch?v=...",
      "id": "...",
      "duration": 240
    }
  ],
  "current": {
    "title": "Música Tocando Agora",
    "url": "https://www.youtube.com/watch?v=...",
    "id": "...",
    "duration": 200
  }
}
```

#### POST /music/leave
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "message": "Left voice channel"
}
```

#### POST /music/spotify/play
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678,
  "channel_id": 987654321098765432,
  "spotify_uri": "spotify:track:4uLU6hMCjMI75M1A2tKUQC"
}
```

**Formatos Suportados:**

- Track: `spotify:track:4uLU6hMCjMI75M1A2tKUQC` ou `https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC`
- Playlist: `spotify:playlist:37i9dQZF1DXcBWIGoYBM5M` ou `https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M`
- Album: `spotify:album:1ATL5GLyefJaxhQzSPVrLX` ou `https://open.spotify.com/album/1ATL5GLyefJaxhQzSPVrLX`

**Resposta (Sucesso):**

```json
{
  "success": true,
  "tracks_queued": 1,
  "message": "Now playing: Song Title"
}
```

**Resposta (Playlist/Album):**

```json
{
  "success": true,
  "tracks_queued": 15,
  "message": "Added 15 track(s) to queue"
}
```

### Text-to-Speech

#### POST /tts/speak
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678,
  "channel_id": 987654321098765432,
  "text": "Olá! Este é um teste de síntese de voz."
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "message": "Speaking..."
}
```

**Resposta (Erro - Dependência Ausente):**
```json
{
  "success": false,
  "error": "TTS unavailable: missing dependency or ELEVEN_API_KEY"
}
```

#### POST /tts/piper/speak
Requer `TTS_PROVIDER=piper`.

**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678,
  "channel_id": 987654321098765432,
  "text": "Olá! Este é um teste de síntese de voz com Piper."
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "message": "Speaking with Piper..."
}
```

#### POST /tts/omnivoice/speak
**Corpo da Requisição:**
```json
{
  "guild_id": 123456789012345678,
  "channel_id": 987654321098765432,
  "text": "Olá! Este é um teste de síntese de voz com OmniVoice."
}
```

**Resposta (Sucesso):**
```json
{
  "success": true,
  "message": "Speaking with OmniVoice..."
}
```

#### POST /tts/preview

Gera áudio WAV sem entrar em canal de voz. `provider` aceita `piper` (padrão) ou `omnivoice`, desde que configurado. `xai` e `elevenlabs` não são suportados.

```bash
curl -X POST http://localhost:5000/tts/preview \
  -H "Content-Type: application/json" \
  -d '{"text":"Olá!","provider":"piper"}' -o preview.wav
```

### Transcrição

#### POST /stt/transcribe

Encaminha um arquivo de áudio (multipart, campo `file`, campo opcional `prompt`) ao sidecar Whisper, qualquer que seja o `WHISPER_PROVIDER`.

```bash
curl -X POST http://localhost:5000/stt/transcribe -F "file=@preview.wav;type=audio/wav"
```

**Resposta (Sucesso):**
```json
{
  "text": "Olá!"
}
```

### Chatbot

#### POST /chatbot/message
**Corpo da Requisição:**
```json
{
  "message": "Olá Tangerina, como você está?",
  "context": [
    {"content": "Mensagem anterior", "author": "user123"}
  ]
}
```

Em `context`, `"role": "assistant"` marca uma mensagem como resposta do bot. Os demais itens são tratados como mensagens do usuário.

**Resposta (Sucesso):**
```json
{
  "success": true,
  "response": "Olá! Estou bem, obrigado por perguntar! Como posso ajudar você hoje?"
}
```

### Respostas de Erro Comuns

#### 400 Bad Request
```json
{
  "error": "Request body is required"
}
```

#### 503 Service Unavailable
```json
{
  "error": "Bot is not ready yet"
}
```

#### 500 Internal Server Error
```json
{
  "error": "Error message here"
}
```

### Notas sobre a API

- Todos os valores `guild_id` e `channel_id` devem ser inteiros (IDs Discord snowflake)
- Os endpoints POST requerem um corpo JSON com `Content-Type: application/json`, exceto `/stt/transcribe`
- `/music/queue` e `/user/voice-channel` usam parâmetros de query
- Valores de timeout:
  - `/music/play` e `/chatbot/message`: 30 segundos
  - `/music/spotify/play`: 60 segundos
  - `/tts/speak`: 30 segundos, 60 com xAI e fallback para Piper, ou `OMNIVOICE_TIMEOUT` com OmniVoice
  - `/tts/piper/speak`: 30 segundos
  - `/tts/omnivoice/speak`: `OMNIVOICE_TIMEOUT` + 30 segundos
  - Todos os outros endpoints: 10 segundos
- `/tts/speak` usa o provedor definido em `TTS_PROVIDER`
- `/music/play` entra sozinho no canal de voz informado. Os demais endpoints de música requerem que o bot esteja em um canal de voz (use `/enter-channel` primeiro)
