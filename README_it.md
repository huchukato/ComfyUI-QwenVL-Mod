# **QwenVL-Mod per ComfyUI**

<p align="center">
  <img src="https://raw.githubusercontent.com/huchukato/ComfyUI-QwenVL-Mod/main/img/banner.jpg" alt="QwenVL-Mod Banner" width="100%" />
</p>

[![ComfyUI](https://img.shields.io/badge/ComfyUI-Custom%20Node-blue?style=for-the-badge&logo=python)](https://github.com/comfyanonymous/ComfyUI)
[![License](https://img.shields.io/badge/License-GPL--3.0-green?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red?style=for-the-badge&logo=pytorch)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%2B-black?style=for-the-badge&logo=nvidia)](https://developer.nvidia.com/cuda-zone)
[![Downloads](https://img.shields.io/github/downloads/huchukato/ComfyUI-QwenVL-Mod/total?style=for-the-badge&logo=github)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Stars](https://img.shields.io/github/stars/huchukato/ComfyUI-QwenVL-Mod?style=for-the-badge&logo=github)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Issues](https://img.shields.io/github/issues/huchukato/ComfyUI-QwenVL-Mod?style=for-the-badge&logo=github)](https://github.com/huchukato/ComfyUI-QwenVL-Mod/issues)

[![LightningAI](https://pl-bolts-doc-images.s3.us-east-2.amazonaws.com/app-2/studio-badge.svg)](https://lightning.ai/huchukato/environments/comfyui-v0-14-2-qwen3-vl-autoprompt)

Il custom node ComfyUI-QwenVL integra la potente serie di modelli vision-linguaggio (LVLM) Qwen-VL di Alibaba Cloud, inclusi i più recenti Qwen3-VL, oltre a backend GGUF e supporto solo testo Qwen3. Questo nodo avanzato abilita funzionalità multimodali AI senza soluzione di continuità nei tuoi workflow ComfyUI, permettendo efficiente generazione di testo, comprensione di immagini e analisi video.

## Chat Qwen per il workflow

Apri **Qwen Chat** dalla barra laterale di ComfyUI per conversare con un modello Qwen locale mentre lavori sul graph corrente. L'assistente può analizzare i nodi esistenti, modificare valori dei widget validati, attivare o bypassare nodi e accodare il workflow quando richiesto esplicitamente.

- Seleziona il backend **GGUF** oppure **HF / Transformers** e uno dei modelli configurati localmente.
- Puoi chiedere, ad esempio: `Imposta il KSampler a 25 step e avvia il workflow`.
- Attiva **Scarica Qwen prima di avviare il workflow** per liberare la memoria del modello chat prima di esecuzioni WAN, LTX o MiniMax pesanti.
- Cronologia e preferenze vengono conservate soltanto nel local storage del browser e si cancellano con **Nuova chat**.
- La prima versione non può aggiungere, collegare o eliminare nodi e non esegue JavaScript, shell, operazioni filesystem o rete arbitrarie.

L'assistente applica esclusivamente un protocollo ristretto e validato. Output del modello che indicano nodi, widget, valori od operazioni sconosciuti vengono rifiutati e riportati nella conversazione. Il pulsante Stop interrompe l'attesa nel browser; un'inferenza già partita nel backend potrebbe continuare fino al completamento.

<img width="749" height="513" alt="Qwen3-VL-Mod" src="https://github.com/user-attachments/assets/0f10b887-1953-4923-b813-37ccacb8a9aa" />

## 🛠️ **Fix OOM per QwenVL (v2.2.3)**

### Problema risolto
Gli utenti riscontravano errori **Out of Memory (OOM)** con il nodo QwenVL, anche avendo VRAM sufficiente (31GB totale, 22GB libera). Il modello Qwen3-VL richiede solo ~741MB ma PyTorch limitava l'allocazione a ~17GB a causa di un'impostazione errata del memory fraction.

### 🔧 Soluzioni implementate
1. **Ottimizzazioni memoria**: `max_tokens` ridotto da 4096→2048, garbage collection aggressiva
2. **Gestione OOM**: Rilevamento automatico con retry e fallback CPU
3. **Debug avanzato**: Tracking dettagliato memoria GPU (allocated, reserved, free)
4. **Controllo utente**: Funzioni per verificare e impostare il memory fraction PyTorch

### 🎯 Risultati
- **Meno OOM**: Errori drasticamente ridotti
- **Maggiore stabilità**: Gestione memoria più efficiente
- **Debugging completo**: Possibilità di diagnosticare problemi PyTorch

### 💡 Utilizzo delle nuove funzioni
```python
# Verifica impostazioni PyTorch
from AILab_QwenVL import check_pytorch_memory
check_pytorch_memory()

# Imposta memory fraction personalizzata
from AILab_QwenVL import set_pytorch_memory_fraction
set_pytorch_memory_fraction(0.8)  # 80% della GPU
```

## 🧠 VRAM Cleanup Node

Il nodo **VRAM Cleanup** gestisce la memoria VRAM nei workflow ComfyUI, progettato per prevenire crash e ottimizzare le prestazioni su sistemi con VRAM limitata.

### Modalità
- **Cache Only**: Pulizia leggera della cache CUDA
- **Text Encoder**: Cleanup mirato per i text encoder
- **Full Cleanup**: Scaricamento completo dei modelli e pulizia cache aggressiva
- **T2V + QwenVL Fix**: Modalità speciale per conflitti tra modelli
- **Prevenzione OOM**: Cleanup completo quando la VRAM è quasi piena
- **Debug**: Modalità diagnostica per problemi di memoria

### Compatibilità
- ✅ **CUDA 12.8 (RunPod)**: Compatibilità nativa
- ✅ **CUDA 13 (VastAI)**: Ottimizzato con memory pressure multipla
- ✅ **Tutti i nodi QwenVL**: Cleanup automatico nel blocco `finally`
- `model_management.unload_all_models()` per scaricamento forzato
- `torch.cuda.empty_cache()` per pulizia cache CUDA
- `gc.collect()` per garbage collection Python
- Memory pressure con tensori temporanei per forzare release VRAM
- Sincronizzazione CUDA per operazioni sicure

### 📋 **Posizione nel Workflow**
```
T2V → VRAM Cleanup (Full Cleanup) → I2V-1 → VRAM Cleanup (Full Cleanup) → I2V-2 → VRAM Cleanup (Full Cleanup) → I2V-3
```

---

## **📰 Notizie & Aggiornamenti**
* **2026/09/22**: **v2.8.14 — Rimosso nodo Livepeer duplicato**. [[Aggiornamenti](update.md#version-2814-20260922)]
> 🌐 `AILab_LivepeerRender` non compare più nel menu; i vecchi workflow si caricano comunque tramite `legacy_aliases.js`.

* **2026/09/22**: **v2.8.13 — Branding nodi in stile Pixaroma e chat styling**. [[Aggiornamenti](update.md#version-2813-20260922)]
> 🎨 **Colori nodi**: ogni famiglia QwenVL-Mod (Vision, Vision GGUF, Prompt Enhancer, Livepeer, Utils) ha ora colori distinti per titolo/corpo, preservando sempre le scelte dell’utente.
> 💬 **Chat sidebar**: composer racchiuso in un pannello stilizzato con un foglio di stile condiviso per un aspetto più pulito e moderno.

* **2026/09/22**: **v2.8.12 — Pony→Natural Language anche nei preset QwenVL**. [[Aggiornamenti](update.md#version-2812-20260922)]
> 🐴 **Pony→Natural Language**: ora disponibile sia come **stile PromptEnhancer** (solo testo) che come **preset QwenVL** (con immagine). Converte tag Danbooru/Pony in prompt natural-language puliti per Flux, Krea, Qwen-Image 2.1 e altri modelli.

* **2026/09/22**: **v2.8.11 — Rimossa guida chat MiniMax ridondante**. [[Aggiornamenti](update.md#version-2811-20260922)]
> 🧹 Rimossa la guida `_chat_guides.mmh3_acceleration`: lo switching delle modalità di accelerazione MiniMax è gestito deterministicamente dai selettori di Qwen Chat e dagli shortcut `use native/10eros/turbo`, quindi la guida aggiuntiva non serviva più.

* **2026/09/22**: **v2.8.10 — Pony→Natural Language spostato su PromptEnhancer**. [[Aggiornamenti](update.md#version-2810-20260922)]
> 🐴 **Pony→Natural Language**: Il converter generico da tag Danbooru/Pony a natural-language è ora uno **stile del PromptEnhancer** (HF + GGUF), sostituendo i vecchi stili `Pony→Z-Image` e `Pony→Flux`. Per Flux, Krea, Qwen-Image 2.1 e altri modelli d'immagine.

* **2026/09/22**: **v2.8.9 — Preset unico Pony→Natural Language**. [[Aggiornamenti](update.md#version-289-20260922)]
> 🐴 **Pony→Natural Language**: Sostituiti i preset model-specifici `Pony→Z-Image` e `Pony→Flux` con un unico converter generico.

* **2026/09/16**: **v2.7.0 — Qwen Workflow Chat, allegati immagine, azioni guidate e modelli Qwen 3.8**. [[Aggiornamenti](update.md#version-270-20260916)]
> **Qwen Workflow Chat**: Assistente nativo nella sidebar ComfyUI con azioni validate sul workflow, choices cliccabili, recupero del JSON malformato, routing basato sui preset ed esecuzione autonoma della coda.
> **Chat con immagini**: Analisi automatica delle immagini del workflow oppure allegato prioritario direttamente in chat, con anteprima, ridimensionamento e rimozione.
> **Interfaccia rifinita**: Ripetizione dell’ultimo messaggio, indicatore di attività, layout dei messaggi migliorato e selettore persistente inglese/italiano.
> **Modelli e memoria**: Qwen3.8 9B Q8 GGUF è il modello chat predefinito, il thinking riceve un budget token maggiore e il modello chat viene scaricato dalla memoria prima del workflow.
> **Diagnostica**: Ridotto lo spam delle ricerche in cache mantenendo visibili caricamento modelli, elaborazione immagini, generazione ed errori.

* **2026/09/03**: **v2.6** 🎬 **Dropdown Camera & Style Tag + Converter Pony + Qwen 3.8 + LTX 2.3 FL2VA + MiniMax H3 Loop Mode**. [[Aggiornamenti](update.md#version-26-20260903)]
> 🎥 **Dropdown Camera Tag**: Nuovo parametro `camera_tag` in tutti i nodi con 19 movimenti camera (STATIC_CAMERA, SLOW/FAST ZOOM, PAN, TILT, DOLLY, TRACKING, CRANE, ORBIT, HANDHELD, ROLL). Tag iniettati come prefisso + re-iniettati alla fine per recency bias. STATIC_CAMERA sovrascrive RICHNESS RULES.
> 🎨 **Dropdown Style Tag**: Nuovo parametro `style_tag` nel PromptEnhancer (solo T2V) con 12 stili visivi (ANIME, PHOTOREALISTIC, 3DCG, CARTOON, CLAYMATION, WATERCOLOR, VINTAGE, NOIR, CYBERPUNK, FANTASY, SOFTFOCUS, HENTAI).
> 🐴 **Converter Pony**: Preset per convertire tag Danbooru in prompt natural-language per modelli d'immagine. (Unificato nel preset generico `🎨 Pony→Natural Language` in v2.8.9.) Preset `🖼️ Tags` riscritto genera tag Pony/SDXL con prefisso `score_9`.
> 🧠 **Modelli Qwen 3.8**: Aggiunti Qwen3.8-27B-Uncensored-Heretic-Abliterated (VL), Qwen3.8-4B-Distill-heretic e Qwen3.8-9B-heretic-uncensored (testo). Passati a pesi armand0e riparati Qwen3.5-9B-heretic.
> 🎬 **LTX 2.3 FL2VA**: Nuovi preset FL2VA (5s/10s/20s) + preset 10s/20s I2V/T2V. Dropdown riordinato I2V → FL2VA → T2V. Supporto tag Danbooru in tutti i preset LTX 2.3.
> 🎬 **MiniMax H3**: LOOP MODE per FL2VA, coerenza anatomica, trigger [DIALOGUE], tag riferimento [P3]/[P4] per R2VA, priorità testo utente in I2VA, suoni sessuali obbligatori, tag controllo camera.
> ⚡ **PromptEnhancer**: max_tokens predefinito aumentato a 8192 (era 1024). Rimosso `custom_system_prompt`.
> 🐛 **Fix**: Compatibilità Python 3.12 + crash rope_scaling=None, TypeError PromptEnhancer, import SageAttention 2.x, fallback config qwen3_5→qwen3_vl, pulizia lista modelli.

* **2026/08/11**: **v2.5.1** 🚀 **MiniMax-H3 Turbo LoRA + Diffusion Ufficiale + Text Encoder Uncensored**. [[Aggiornamenti](update.md#version-251-20260811)]
> ⚡ **Turbo LoRA**: Nuovi workflow 4–8 step (`MiniMaxH3-Turbo-*-Qwen3VL.json`) con `Larryvrh/ComfyUI-MiniMax-H3-Turbo` e `minimax_h3_turbo_v4_step600_ema.safetensors`.
> 📦 **Modelli**: T2VA/I2VA/FL2VA usano il diffusion model ufficiale `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (Comfy-Org). R2VA mantiene il ref2va ufficiale. Il text encoder rimane `qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors` (ethanfel).
> 🏷️ **Gestione Tag Espliciti**: I system prompt MiniMax H3 espandono ora tag brevi espliciti (es. `blowjob`, `deepthroat`) in descrizioni cinematografiche NSFW complete, senza rifiuti o richieste di chiarimento.
> 📝 **Docs Aggiornate**: `minimax/Civitai_MiniMaxH3.md` e `runpod/README_MiniMaxH3.md` puntano ai link dei modelli attuali.

* **2026/08/04**: **v2.4** 🚀 **Scoperta Modelli Locali + Qwen3.5 + SageAttention**. [[Aggiornamenti](update.md#version-24-20260804)]
> 🔍 **Scoperta Modelli Locali**: Droppa modelli GGUF/HF nella directory models — appaiono nel dropdown automaticamente, senza editare JSON.
> 🧠 **Supporto Qwen3.5**: Rilevamento architettura da metadati file, disabilitazione thinking mode, top_k=20.
> ⚡ **SageAttention Ripristinato**: Kernel specifici per architettura (Blackwell/Hopper/Ada/Ampere) con fallback SDPA.
> 🛠️ **Gestione VRAM, fix immagini, max_tokens 8192, fix caricamento BitsAndBytes**.

* **2026/07/09**: **v2.3** 🎬 **Nuovi Preset LTX 2.3 + Supporto Multilingua**. [[Aggiornamenti](update.md#version-23-20260709)]
> 🎬 **LTX 2.3 Preset**: Nuovi preset specializzati per LTX 2.3 I2V e T2V con prompting guide ufficiali.
> 🌐 **Supporto Multilingua**: Supporto completo multilingua per tutti i preset LTX 2.3.
> 📝 **Prompting Guide**: Core Actions, Visual Details, Audio per generazione video ottimizzata.
> 🎯 **Formato Semplificato**: Nessuna timeline, singolo paragrafo fluido max 200 parole.
> 🔥 **Supporto NSFW**: Supporto completo NSFW per entrambi i preset LTX 2.3.

* **2026/02/27**: **v2.2.3** 🔧 **Fix Compatibilità CUDA 13 + Rimozione Ridondanze**. [[Aggiornamenti](update.md#version-223-20260227)]
> 🔧 **Rimozione unload_after_run**: Eliminata checkbox ridondante da tutti i nodi QwenVL per prevenire conflitti su CUDA 13.  
> 🐛 **Fix Errori Parametri**: Risolti errori "missing 1 required positional argument: unload_after_run" in tutti i nodi.  
> 🎯 **Interfaccia Semplificata**: Interfaccia più pulita senza parametri ridondanti.  
> 🧠 **VRAM Cleanup Node**: Mantenuto per cleanup manuale quando necessario.  
> 🏆 **Crediti Community**: Ringraziamenti per feedback che ha identificato problemi di ridondanza e parametri.  

* **2026/02/19**: **v2.2.2** 🚀 Fix Critici T2V/I2V + Ottimizzazioni ComfyUI. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-222-20260219)]
> 🚀 **Batch Processing**: Risolto problema critico T2V → GGUF con immagini batch da generazione video.  
> 🔄 **Stesso Modello**: Fix conflitto riutilizzo stesso modello tra T2V e I2V nodes.  
> ⚙️ **Flash Attention 2**: Aggiunto supporto Flash Attention 2 per boost performance su hardware compatibile.  
> ⚙️ **Args ComfyUI**: Ottimizzati argomenti di avvio con features sperimentali validate.  
> 🔧 **keep_model_loaded**: Aggiunto parametro mancante al PromptEnhancer per gestione memoria consistente.  
> 🐳 **Docker Finale**: Build ottimizzato con tutti i fix e performance massima.  

* **2026/02/18**: **v2.2.1** 🔧 Fix Critico VRAM per GGUF + Docker Ottimizzato. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-221-20260218)]
> 🔧 **Fix VRAM GGUF**: Risolto problema critico di leak VRAM che causava crash dopo 2 esecuzioni.  
> 🧹 **Cleanup Aggressivo**: Implementata pulizia VRAM completa per tutti i nodi GGUF (AILab_QwenVL_GGUF e PromptEnhancer).  
> 🚀 **Performance Stabile**: I nodi GGUF ora funzionano in modo affidabile senza accumulare VRAM.  
> 🐳 **Docker Migliorato**: Aggiornati Dockerfile con metodi RunPod testati per Jupyter e FileBrowser.  
> 🔄 **ComfyUI Latest**: Sempre ultima versione stabile senza aggiornamenti manuali.  
> 📡 **SSH Completo**: Server + client SSH per piena funzionalità di rete.  
> 🎯 **Terminale Jupyter**: Adoptato metodo RunPod per terminale funzionante.  

* **2026/02/15**: **v2.2.0** 🎬 Sistema Generazione Story WAN 2.2. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-220-20260215)]
> 🎬 **Story Generation**: Sistema completo per generazione video story a 4 segmenti con WAN 2.2  
> 🔄 **Auto-Split Node**: Nodo intelligente per suddivisione automatica prompt in video continui da 20 secondi  
> 📝 **Show Text Node**: Nodo display testo integrato senza dipendenze esterne  
> 🎯 **Prompt Migliorati**: Prompt WAN 2.2 NSFW Story ottimizzati con formattazione migliorata  
> ⚡ **Performance**: Impostazioni context ottimizzate per modelli 8B (65,536 token)  
> 🐳 **Docker Ready**: Sistema Story completo integrato in container Docker  
> 🎨 **Workflow**: Workflow WAN 2.2 Story pronto all'uso incluso  

* **2026/02/14**: **v2.1.0** Funzione Keep Last Prompt User-Friendly + Supporto NSFW Migliorato + Modelli GGUF Aggiornati. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-210-20260214)]
> [!NOTE]  
> 🔄 **Keep Last Prompt**: Nuovo parametro user-friendly `keep_last_prompt` sostituisce bypass_mode.  
> 🎛️ **Controllo Semplice**: Checkbox intuitivo per mantenere i prompt generati in precedenza.  
> 🎯 **Workflow Ottimizzato**: Genera prompt una volta, poi mantieni i risultati cambiando input.  
> ⚡ **Zero Risorse**: Modalità cache non consuma risorse - risposta istantanea.  
> 📋 **Universale**: Disponibile in tutti i nodi (HF, GGUF, PromptEnhancer, varianti Advanced).  
> 🔥 **Supporto NSFW Forte**: Istruzioni esplicite per generazione contenuti non censurati.  
> 🔦 **Luci Accurate**: Corretta invenzione di luci non presenti nell'immagine originale.  
> 🔄 **Modelli GGUF Aggiornati**: Sostituiti modelli noctrex con mradermacher v2/v3 per migliori performance.  
> 📦 **Selezione Modelli**: Aggiunto Josiefied-Qwen3-VL-4B-Instruct-abliterated-beta-v1 (solo HF).  
* **2026/02/12**: **v2.0.9** Parametro Bypass Mode per persistenza prompt. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-209-20260212)]
> [!NOTE]  
> 🎛️ **Bypass Mode**: Nuovo parametro `bypass_mode` permette di mantenere i prompt generati in precedenza senza rigenerarli.  
> 🔄 **Smart Cache**: Quando bypass mode è abilitato, i nodi recuperano il prompt cached più recente per il modello corrente.  
> 🎯 **Workflow Perfetto**: Genera prompt una volta, poi abilita bypass mode per preservarli cambiando gli input.  
> ⚡ **Zero Risorse**: Bypass mode non consuma risorse computazionali - risposta istantanea.  
> 📋 **Feature Universale**: Disponibile in tutti i nodi (HF, GGUF, PromptEnhancer, varianti Advanced).  
> 🎮 **Controllo Semplice**: Basta attivare/disattivare il checkbox bypass_mode per abilitare/disabilitare persistenza prompt.

* **2026/02/06**: **v2.0.8** Correzioni bug e miglioramenti stabilità. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-208-20260206)]
> [!NOTE]  
> 🐛 **Correzioni Bug**: Risolto errore sintassi JSON nei prompt di sistema e problemi variabili non definite.  
> 🌐 **Supporto Multilingua**: Supporto multilingua completo aggiunto a tutti i preset WAN 2.2.  
> 🎨 **Rilevamento Stile**: Migliorato rilevamento stile visivo per anime, 3D, pixel art e altro.  
> 🔧 **Stabilità**: Ripristinati miglioramenti seed fissi problematici per mantenere operazione stabile.  
> 📝 **Documentazione**: Aggiornato README e changelog con i miglioramenti di oggi.

* **2026/02/04**: **v2.0.7** Sistema intelligente cache prompt con Modalità Seed Fisso. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-207-20260204)]
> [!NOTE]  
> 🧠 **Cache Intelligente**: Cache automatica prompt previene rigenerazione di prompt identici.  
> 🔒 **Modalità Seed Fisso**: Imposta qualsiasi valore seed fisso per mantenere prompt consistenti indipendentemente dalle variazioni multimediali.  
> ⚡ **Boost Performance**: Risposta istantanea per prompt in cache con tempo zero di caricamento modello.  
> 🔧 **Manutenzione Codice**: Rimossi parametri deprecati da tutte le funzioni download per compatibilità futura.  
> 📈 **Miglioramento GGUF**: Aumentata dimensione contesto predefinita da 8192 a 32768 per migliore utilizzo modello.  
> 🔄 **Cache Universale**: Modalità Seed Fisso e cache intelligente ora disponibili su tutti i nodi (HF, GGUF, PromptEnhancer).  
> 🎯 **Logica Semplificata**: Sistema cache semplificato che include sempre seed per comportamento prevedibile su tutti i valori seed.

* **2026/02/03**: **v2.0.6** Miglioramento cinematografia professionale per tutti i preset WAN 2.2. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-206-20260203)]
> [!NOTE]  
> 🎬 **Specifiche Professionali**: Tutti i preset WAN 2.2 ora includono specifiche cinematografiche complete.  
> 📹 **Dettagli Tecnici**: Sorgenti luminose, tipi ripresa, specifiche lenti, movimenti camera, requisiti tonalità colore.  
> 🎯 **Branding Coerente**: Aggiornati nomi preset con branding famiglia WAN per migliore organizzazione.

* **2026/02/01**: **v2.0.5** Preset storyboard esteso aggiunto per continuità formato WAN 2.2. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-205-20260201)]
> [!NOTE]  
> 🎬 **Storyboard Esteso**: Nuovo preset per generazione storyboard-to-storyboard senza soluzione di continuità con formato timeline.  
> 🔄 **Focus Continuità**: Ogni paragrafo ripete contenuto precedente per transizioni fluide.  
> 🎯 **Compatibile WAN 2.2**: Stessa struttura timeline e supporto NSFW del preset I2V.

* **2026/03/06**: **v2.2.4** 🔧 **Fix OOM Critico + Rimozione Quantizzazione**. [[Aggiornamenti](update.md#version-224-20260306)]
> 🚨 **BitsAndBytes Disabilitato**: Rimosso quantizzazione problematica che causava OOM su RTX 5090.  
> ✅ **Solo FP16**: Tutti i nodi HF ora usano FP16 stabile (~6GB VRAM).  
> 🎯 **Interfaccia Pulita**: Rimosso dropdown quantizzazione - usa nodi GGUF per modelli quantizzati.  
> 🔧 **Entrambi i Nodi Fixati**: Applicati fix a nodi Standard e Advanced con parametri consistenti.  
> 💡 **Guida Utente**: Nodi HF per qualità, nodi GGUF per quantizzazione - separazione chiara.

* **2026/02/27**: **v2.2.3** 🔧 **Compatibilità CUDA 13 + Rimozione Ridondanze**. [[Aggiornamenti](update.md#version-223-20260227)]
> 🔧 **Rimosso unload_after_run**: Eliminato checkbox ridondante da tutti i nodi QwenVL per prevenire conflitti CUDA 13.  
> 🐛 **Fix Errori Parametri**: Risolti errori "missing 1 required positional argument: unload_after_run" in tutti i nodi.  
> 🎯 **Interfaccia Semplificata**: Interfaccia nodo più pulita senza parametri ridondanti.  
> 🧠 **Nodo Cleanup VRAM**: Mantenuto per cleanup manuale quando necessario.

* **2026/02/01**: **v2.0.4** Aggiornamento stabilità - rimosso SageAttention per migliore compatibilità e affidabilità output modello. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-204-20260201)]
> [!NOTE]  
> 🔧 **Flash Attention 2 Rimosso**: Eliminata complessità e problemi interferenza per performance modello stabili.  
> ⚡ **Flash Attention 2**: Ancora disponibile per 2-3x velocità su hardware compatibile.  
> 🛡️ **Stabilità Migliorata**: Pipeline attention pulita con SDPA come fallback affidabile.

* **2026/02/01**: **v2.0.3** Correzione compatibilità SageAttention per patching corretto su versioni transformer. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-203-20260201)]
> [!NOTE]  
> 🔧 **Correzione Critica**: Risolto AttributeError che impediva Flash Attention 2 di funzionare con certe versioni transformer.  
> ⚡ **Performance Ripristinata**: 2-5x velocità ora funziona correttamente con quantizzazione 8-bit su hardware compatibile.

* **2026/02/01**: **v2.0.2** Accessibilità modelli migliorata, logica prompt personalizzata migliorata, espanso generazione contenuti NSFW. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-202-20260201)]
> [!NOTE]  
> 🚀 **Modelli Abliterated Free**: Aggiunti modelli senza token non censurati come predefiniti per migliore accessibilità.  
> 🔧 **Correzione Prompt Personalizzato**: Ora combina con template preset invece di sostituirli su tutti i nodi.  
> 📝 **NSFW Migliorato**: Descrizioni complete per contenuti adulti con specifiche dettagliate atti.  
> 🎬 **Priorità WAN 2.2**: Spostato preset generazione video in posizione superiore per accesso workflow più rapido.

* **2026/01/30**: **v2.0.1-enhanced** Aggiunto supporto Flash Attention 2 e integrazione WAN 2.2. [[Aggiornamenti](https://github.com/huchukato/ComfyUI-QwenVL-Mod/blob/main/update.md#version-201-enhanced-20260130)]
> [!NOTE]  
> 🚀 **Flash Attention 2**: 2-5x boost performance con attention quantizzato 8-bit per GPU RTX 30+.  
> 🎬 **Integrazione WAN 2.2**: Nuovi prompt specializzati per generazione video cinematografica - converti immagini/video in descrizioni timeline 5-secondi (I2V) o testo a video (T2V) con direzione scena professionale.

* **2025/12/22**: **v2.0.0** Aggiunti nodi supportati GGUF e nodi Prompt Enhancer. [[Aggiornamenti](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/update.md#version-200-20251222)]
> [!IMPORTANT]  
> Installa llama-cpp-python prima di eseguire nodi GGUF [istruzioni](https://github.com/abetlen/llama-cpp-python)

![600346260_122188475918461193_3763807942053883496_n](https://github.com/user-attachments/assets/bc9450d9-1695-452d-9e46-f05a4bf315de)
* **2025/11/10**: **v1.1.0** Revisione runtime con selettore modalità attention, rilevamento automatico flash-attn, cache più intelligente, e controlli quantizzazione/torch.compile in entrambi i nodi. [[Aggiornamenti](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/update.md#version-110-20251110)]
* **2025/10/31**: **v1.0.4** Modelli Personalizzati Supportati [[Aggiornamenti](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/update.md#version-104-20251031)]
* **2025/10/22**: **v1.0.3** Elenco modelli aggiornato [[Aggiornamenti](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/update.md#version-103-20251022)]
* **2025/10/17**: **v1.0.0** Rilascio Iniziale  
  * Supporto per serie modelli Qwen3-VL.  
  * Download automatico modelli da Hugging Face.  
  * Quantizzazione al volo (4-bit, 8-bit, FP16).  
  * Sistema Preset e Prompt Personalizzati per uso flessibile e facile.  
  * **Include sia nodo standard che avanzato** per utenti di tutti i livelli.  
  * Salvaguardie hardware-aware per compatibilità modelli FP8.  
  * Supporto input immagine e video (sequenza frame).  
  * Opzione "Keep Model Loaded" per performance migliorate su esecuzioni sequenziali.  
  * **Parametro Seed** per generazione riproducibile.

[![QwenVL_V1.0.0r](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/example_workflows/QWenVL.jpg)](https://github.com/1038lab/ComfyUI-QwenVL/blob/main/example_workflows/QWenVL.json)

## **✨ Funzionalità**

[![Multimodal](https://img.shields.io/badge/Multimodal-Image%20%7C%20Video%20%7C%20Text-purple?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Models](https://img.shields.io/badge/Models-Qwen3%20%7C%20GGUF-blue?style=flat-square)](https://huggingface.co/Qwen)
[![Quantization](https://img.shields.io/badge/Quantization-4%20%7C%208%20%7C%2016%20bit-orange?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Performance](https://img.shields.io/badge/Performance-Flash%20Attention%20%7C%20SDPA-green?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![WAN2.2](https://img.shields.io/badge/WAN%202.2-Video%20Generation-red?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Caching](https://img.shields.io/badge/Caching-Smart%20%7C%20Persistent-yellow?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)
[![Bypass](https://img.shields.io/badge/Bypass-Prompt%20Persistence-green?style=flat-square)](https://github.com/huchukato/ComfyUI-QwenVL-Mod)

* **Nodi Standard & Avanzati**: Include nodo QwenVL semplice per uso rapido e nodo QwenVL (Avanzato) con controllo fine-grained sulla generazione.  
* **Enhancer Prompt**: Enhancer prompt solo testo dedicati per backend HF e GGUF.  
* **Preset & Prompt Personalizzati**: Scegli da elenco comodo preset prompt o scrivi i tuoi per controllo completo. I prompt personalizzati ora combinano con template preset per flessibilità migliorata.  
* **Cache Intelligente Prompt**: Sistema cache automatico previene rigenerazione di prompt identici, migliorando dramaticamente performance per input ripetuti. La cache persiste riavvii ComfyUI.  
* **🎛️ Bypass Mode**: Nuovo parametro `bypass_mode` permette di mantenere i prompt generati in precedenza senza rigenerarli. Genera una volta, poi abilita bypass mode per preservare i prompt cambiando gli input. Zero risorse in modalità bypass.  
* **Modalità Seed Fisso**: Imposta seed = 1 per ignorare cambiamenti immagine/video e mantenere prompt consistenti indipendentemente dalle variazioni multimediali. Perfetto per output workflow stabili.  
* **Integrazione WAN 2.2**: Prompt specializzati per generazione WAN 2.2 I2V (immagine-a-video) e T2V (testo-a-video) con specifiche cinematografiche professionali e struttura timeline cinematografica. Preset I2V prioritizzato per accesso workflow più rapido.  
* **Cinematografia Professionale**: Tutti i preset WAN 2.2 includono specifiche tecniche complete - sorgenti luminose, tipi ripresa, specifiche lenti, movimenti camera e requisiti tonalità colore per generazione video professionale.  
* **Storyboard Esteso**: Nuovo preset per generazione storyboard-to-storyboard senza soluzione di continuità con compatibilità formato WAN 2.2, focus continuità e dettagli cinematografia professionale.  
* **Branding Famiglia WAN**: Nomi coerenti su tutti i preset WAN 2.2 per migliore organizzazione e chiarezza workflow.  
* **Modelli Abliterated Free**: Modelli predefiniti includono opzioni non censurate senza token (Qwen3-4B-abliterated-TIES, Qwen3-8B-abliterated-TIES) per accessibilità immediata.  
* **Supporto Multi-Modello**: Cambia facilmente tra vari modelli ufficiali Qwen-VL con ordinamento intelligente 4B-primo per efficienza VRAM.  
* **Download Automatico Modelli**: I modelli sono scaricati automaticamente al primo utilizzo.  
* **Quantizzazione Intelligente**: Bilancia VRAM e performance con opzioni 4-bit, 8-bit e FP16. Quantizzazione 8-bit abilitata predefinita per accessibilità ottimale.  
* **Attention Ottimizzato**: Pipeline attention pulita con supporto Flash Attention 2 e fallback stabile SDPA. Nessun patching complesso che potrebbe interferire con output modello.  
* **Hardware-Aware**: Rileva automaticamente capacità GPU e previene errori con modelli incompatibili (es. FP8).  
* **Generazione Riproducibile**: Usa parametro seed per output consistenti, con Modalità Seed Fisso per stabilità ultima.  
* **Gestione Memoria**: Opzione "Keep Model Loaded" per mantenere modello in VRAM per elaborazione più rapida. **Nuovo parametro `unload_after_run`** per scaricare aggressivamente la memoria dopo ogni esecuzione, prevenendo errori OOM in sistemi con VRAM limitata.  
* **Supporto Immagine & Video**: Accetta sia immagini singole che sequenze frame video come input.  
* **Gestione Errori Robusta**: Fornisce messaggi errore chiari per problemi hardware o memoria.  
* **Output Console Pulito**: Log console minimi e informativi durante operazione.

## **🚀 Installazione**

1. Clona questo repository nella tua directory ComfyUI/custom_nodes:  
   ```
   cd ComfyUI/custom_nodes  
   git clone https://github.com/huchukato/ComfyUI-QwenVL-Mod.git
   ```
2. Installa le dipendenze richieste:  
   ```
   cd ComfyUI/custom_nodes/ComfyUI-QwenVL-Mod  
   pip install -r requirements.txt
   ```

3. Riavvia ComfyUI.

### **Installazione Opzionale: Flash Attention 2**

Per 2-3x boost performance con GPU compatibili:

```bash
# Installa Flash Attention 2 (raccomandato)
pip install flash-attn --no-build-isolation

# O compila da sorgente
git clone https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
python setup.py install
```

**Requisiti per Flash Attention 2:**
-- NVIDIA GPU con capability >= 8.6 (serie RTX 20/30/40/50)
-- CUDA >= 12.0
-- PyTorch >= 2.3.0

Vedi [sezione Flash Attention 2](#-boost-performance-flash-attention-2) per dettagli.

## **🧭 Panoramica Nodi**

### **Nodi Transformers (HF)**
- **QwenVL**: Inferenza vision-linguaggio rapida (immagine/video + preset/prompt personalizzati).  
- **QwenVL (Avanzato)**: Controllo completo su parametri sampling, device e performance.  
- **QwenVL Prompt Enhancer**: Miglioramento prompt solo testo (supporta sia modelli testo Qwen3 che modelli QwenVL in modalità testo).  

### **Nodi GGUF (llama.cpp)**
- **QwenVL (GGUF)**: Inferenza vision-linguaggio GGUF.  
- **QwenVL (GGUF Avanzato)**: Controlli GGUF estesi (contesto, layer GPU, ecc.).  
- **QwenVL Prompt Enhancer (GGUF)**: Miglioramento prompt solo testo GGUF.  

## **🧩 Nodi GGUF (backend llama.cpp)**

Questo repository include nodi **GGUF** powered by `llama-cpp-python` (separati dai nodi basati Transformers).

- **Nodi**: `QwenVL (GGUF)`, `QwenVL (GGUF Avanzato)`, `QwenVL Prompt Enhancer (GGUF)`
- **Cartella modelli** (predefinito): `ComfyUI/models/llm/GGUF/` (configurabile via `gguf_models.json`)
- **Requisito vision**: installa wheel `llama-cpp-python` con capacità vision che fornisce `Qwen3VLChatHandler` / `Qwen25VLChatHandler`  
  Vedi [llama-cpp-python install guide](https://github.com/abetlen/llama-cpp-python)

## **🗂️ File Configurazione**

- **Modelli HF**: `hf_models.json`  
  - `hf_vl_models`: modelli vision-linguaggio (usati da nodi QwenVL).  
  - `hf_text_models`: modelli solo testo (usati da Prompt Enhancer).  
- **Modelli GGUF**: `gguf_models.json`  
- **Prompt di sistema**: `presets/*.json` — un file per famiglia (preset VL + stili prompt-enhancer); un `AILab_System_Prompts.json` creato dall'utente resta supportato come overlay.  

## **📥 Download Modelli**

I modelli saranno scaricati automaticamente al primo utilizzo. Se preferisci scaricarli manualmente, mettili nella directory ComfyUI/models/LLM/Qwen-VL/.

### **Modelli Vision HF (Qwen-VL)**
| Modello | Link |
| :---- | :---- |
| Qwen3-VL-2B-Instruct | [Download](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) |
| Qwen3-VL-2B-Thinking | [Download](https://huggingface.co/Qwen/Qwen3-VL-2B-Thinking) |
| Qwen3-VL-2B-Instruct-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-FP8) |
| Qwen3-VL-2B-Thinking-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-2B-Thinking-FP8) |
| Qwen3-VL-4B-Instruct | [Download](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| Qwen3-VL-4B-Thinking | [Download](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking) |
| Qwen3-VL-4B-Instruct-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-FP8) |
| Qwen3-VL-4B-Thinking-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking-FP8) |
| Qwen3-VL-8B-Instruct | [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| Qwen3-VL-8B-Thinking | [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking) |
| Qwen3-VL-8B-Instruct-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8) |
| Qwen3-VL-8B-Thinking-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking-FP8) |
| Qwen3-VL-32B-Instruct | [Download](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) |
| Qwen3-VL-32B-Thinking | [Download](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking) |
| Qwen3-VL-32B-Instruct-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct-FP8) |
| Qwen3-VL-32B-Thinking-FP8 | [Download](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking-FP8) |

### **Modelli Testo HF (Qwen3)**
| Modello | Link |
| :---- | :---- |
| Qwen3-0.6B | [Download](https://huggingface.co/Qwen/Qwen3-0.6B) |
| Qwen3-4B-Instruct-2507 | [Download](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| qwen3-4b-Z-Image-Engineer | [Download](https://huggingface.co/BennyDaBall/qwen3-4b-Z-Image-Engineer) |

### **Modelli GGUF (Download Manuale)**
| Gruppo | Modello | Repo | Alt Repo | File Modelli | MMProj |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Qwen testo (GGUF) | Qwen3-4B-GGUF | [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) |  | Qwen3-4B-Q4_K_M.gguf, Qwen3-4B-Q5_0.gguf, Qwen3-4B-Q5_K_M.gguf, Qwen3-4B-Q6_K.gguf, Qwen3-4B-Q8_0.gguf |  |
| Qwen-VL (GGUF) | Qwen3-VL-4B-Instruct-GGUF | [Qwen/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) |  | Qwen3VL-4B-Instruct-F16.gguf, Qwen3VL-4B-Instruct-Q4_K_M.gguf, Qwen3VL-4B-Instruct-Q8_0.gguf | mmproj-Qwen3VL-4B-Instruct-F16.gguf |
| Qwen-VL (GGUF) | Qwen3-VL-8B-Instruct-GGUF | [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) |  | Qwen3VL-8B-Instruct-F16.gguf, Qwen3VL-8B-Instruct-Q4_K_M.gguf, Qwen3VL-8B-Instruct-Q8_0.gguf | mmproj-Qwen3VL-8B-Instruct-F16.gguf |
| Qwen-VL (GGUF) | Qwen3-VL-4B-Thinking-GGUF | [Qwen/Qwen3-VL-4B-Thinking-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking-GGUF) |  | Qwen3VL-4B-Thinking-F16.gguf, Qwen3VL-4B-Thinking-Q4_K_M.gguf, Qwen3VL-4B-Thinking-Q8_0.gguf | mmproj-Qwen3VL-4B-Thinking-F16.gguf |
| Qwen-VL (GGUF) | Qwen3-VL-8B-Thinking-GGUF | [Qwen/Qwen3-VL-8B-Thinking-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking-GGUF) |  | Qwen3VL-8B-Thinking-F16.gguf, Qwen3VL-8B-Thinking-Q4_K_M.gguf, Qwen3VL-8B-Thinking-Q8_0.gguf | mmproj-Qwen3VL-8B-Thinking-F16.gguf |

## **📖 Utilizzo**

### **Uso Base**

1. Aggiungi il nodo **"QwenVL"** dalla categoria 🧪AILab/QwenVL.  
2. Seleziona il **model\_name** che desideri utilizzare.  
3. Connetti un'immagine o video (sequenza frame) al nodo.  
4. Scrivi il tuo prompt usando campo preset o personalizzato.  
5. Esegui il workflow.

### **Uso Avanzato**

Per più controllo, usa il nodo **"QwenVL (Avanzato)"**. Questo ti dà accesso a parametri generazione dettagliati come temperatura, top\_p, beam search e selezione device.

## **⚙️ Parametri**

| Parametro | Descrizione | Predefinito | Range | Nodi |
| :---- | :---- | :---- | :---- | :---- |
| **model\_name** | Il modello Qwen-VL da usare. | Qwen3-VL-4B-Instruct | \- | Standard & Avanzato |
| **quantization** | Quantizzazione al volo. Ignorata per modelli pre-quantizzati (es. FP8). | 8-bit (Bilanciato) | 4-bit, 8-bit, None | Standard & Avanzato |
| **preset\_prompt** | Selezione di prompt predefiniti per compiti comuni. | "Describe this..." | Testo qualsiasi | Standard & Avanzato |
| **custom\_prompt** | Sostituisce preset prompt se fornito. |  | Testo qualsiasi | Standard & Avanzato |
| **max\_tokens** | Numero massimo nuovi token da generare. | 1024 | 64-2048 | Standard & Avanzato |
| **keep\_model\_loaded** | Mantiene modello in VRAM per esecuzioni successive più veloci. | True | True/False | Standard & Avanzato |
| **seed** | Seed per risultati riproducibili. | 1 | 1 \- 2^64-1 | Standard & Avanzato |
| **temperature** | Controlla casualità. Valori più alti = più creativi. (Usato quando num\_beams è 1). | 0.6 | 0.1-1.0 | Solo Avanzato |
| **top\_p** | Soglia sampling nucleo. (Usato quando num\_beams è 1). | 0.9 | 0.0-1.0 | Solo Avanzato |
| **num\_beams** | Numero di beam per beam search. > 1 disabilita sampling temperature/top\_p. | 1 | 1-10 | Solo Avanzato |
| **repetition\_penalty** | Scoraggia token ripetuti. | 1.2 | 0.0-2.0 | Solo Avanzato |
| **frame\_count** | Numero di frame da campionare da input video. | 16 | 1-64 | Solo Avanzato |
| **device** | Sovrascrive selezione device automatica. | auto | auto, cuda, cpu | Solo Avanzato |
| **attention_mode** | Backend attention per ottimizzazione performance. | auto | auto, flash_attention_2, sdpa | Standard & Avanzato |

### **💡 Opzioni Quantizzazione**

| Modalità | Precisione | Uso Memoria | Velocità | Qualità | Raccomandato Per |
| :---- | :---- | :---- | :---- | :---- | :---- |
| None (FP16) | Float 16-bit | Alto | Velocissimo | Migliore | GPU VRAM alta (16GB+) |
| 8-bit (Bilanciato) | Intero 8-bit | Medio | Veloce | Ottimo | Performance bilanciata (8GB+) |
| 4-bit (VRAM-friendly) | Intero 4-bit | Basso | Più lento* | Buono | GPU VRAM bassa (<8GB) |

\* **Nota Velocità 4-bit**: La quantizzazione 4-bit riduce significativamente uso VRAM ma può risultare in performance più lente su alcuni sistemi a causa overhead computazionale dequantizzazione real-time.

### **⚡ Opzioni Modalità Attention**

| Modalità | Descrizione | Velocità | Memoria | Requisiti |
| :---- | :---- | :---- | :---- | :---- |
| **auto** | Seleziona automaticamente Flash Attention 2 se disponibile, fallback SDPA | Veloce | Medio | pacchetto flash-attn |
| **flash_attention_2** | Usa Flash Attention v2 per performance ottimali | Velocissimo | Basso | flash-attn + GPU CUDA |
| **sdpa** | PyTorch nativo Scaled Dot Product Attention | Medio | Medio | PyTorch 2.0+ |

**Requisiti Flash Attention 2:**
-- NVIDIA GPU con capability >= 8.6 (serie RTX 20/30/40/50)
-- CUDA >= 12.0
-- PyTorch >= 2.3.0
-- pacchetto flash-attn installato

### **🤔 Consigli Impostazioni**

| Impostazione | Raccomandazione |
| :---- | :---- |
| **Scelta Modello** | Per molti utenti, Qwen3-VL-4B-Instruct è ottimo punto di partenza. Se hai GPU serie 40, prova versione -FP8 per performance migliori. |
| **Modalità Memoria** | Mantieni keep\_model\_loaded abilitato (True) per performance migliori se prevedi eseguire nodo più volte. Disabilitalo solo se esaurisci VRAM per altri nodi. |
| **Quantizzazione** | Inizia con predefinito 8-bit. Se hai VRAM abbondante (>16GB), passa a None (FP16) per velocità e qualità migliori. Se sei basso in VRAM, usa 4-bit. |
| **Performance** | La prima volta che un modello viene caricato con quantizzazione specifica, può essere lento. Esecuzioni successive (con keep\_model\_loaded abilitato) saranno molto più veloci. |
| **Modalità Attention** | Usa "flash_attention_2" per 2-3x velocità se hai GPU compatibile. Altrimenti usa "auto" per selezione automatica. |

## **🧠 Informazioni Modello**

Questo nodo utilizza serie modelli Qwen-VL, sviluppati dal Qwen Team di Alibaba Cloud. Questi sono potenti modelli vision-linguaggio open-source (LVLM) progettati per capire e processare informazioni sia visive che testuali, rendendoli ideali per compiti come descrizione dettagliata immagini e video.

## **⚡ Boost Performance Flash Attention 2**

Questa integrazione include supporto per **Flash Attention 2**, un'implementazione attention all'avanguardia che fornisce significativi miglioramenti performance:

### **🚀 Guadagni Performance**

| Modello | Flash Attention 2 | Velocità |
|-------|----------------|---------|
| Qwen3-VL-4B | 100% | 150-250% | 1.5-2.5x |

### **🎯 Come Usare**

1. **Installa Flash Attention 2** (vedi [Installazione](#-installazione-opzionale-flash-attention-2))
2. **Seleziona "flash_attention_2"** nel parametro `attention_mode`
3. **Esegui il tuo workflow** - il sistema applica automaticamente l'ottimizzazione

### **🔧 Dettagli Tecnici**

-- **Implementazione**: Usa kernel attention ottimizzati per migliore efficienza memoria
-- **Compatibilità**: Funziona con tutte modalità quantizzazione (4-bit, 8-bit, FP16)
-- **Integrazione**: Si integra senza soluzione di continuità con workflow esistenti
-- **Fallback**: Ripiega automaticamente su SDPA se Flash Attention 2 non è disponibile

### **📋 Checklist Requisiti**

- [ ] pacchetto flash-attn installato
- [ ] VRAM sufficiente per modello scelto
- [ ] GPU compatibile (RTX 20 series o più recente)

### **🐛 Risoluzione Problemi**

**Flash Attention 2 non funziona?**
```bash
# Controlla installazione
python -c "import flash_attn; print('Flash Attention 2 disponibile')"

# Controlla capability GPU
python -c "import torch; print(f'GPU capability: {torch.cuda.get_device_capability()}')"
```

**Problemi Comuni:**
- **"Flash Attention 2 non disponibile"**: Installa il pacchetto e controlla compatibilità GPU
- **"CUDA non disponibile"**: Assicurati di avere installazione PyTorch compatibile CUDA
- **"GPU capability insufficiente"**: Flash Attention 2 richiede serie RTX 20 o più recente

### **📚 Riferimenti**

- [Flash Attention 2 GitHub](https://github.com/Dao-AILab/flash-attention)
- [Flash Attention 2 Paper](https://arxiv.org/abs/2304.01252)
- [Benchmark Performance](https://github.com/Dao-AILab/flash-attention#performance)

## **🎬 Integrazione WAN 2.2**

Questa versione migliorata include prompt specializzati per **WAN 2.2** generazione video, supportando sia workflow I2V (immagine-a-video) che T2V (testo-a-video).

### **🎯 Prompt WAN 2.2 Disponibili**

| Tipo Prompt | Caso Uso | Input | Output | Posizione |
|:---|:---|:---|:---|:---|
| **🍿 Wan 2.2 I2V** | Immagine-a-Video | Immagine + Testo | Timeline cinematografica 5-secondi | Nodi QwenVL |
| **🍿 Wan 2.2 T2V** | Testo-a-Video | Testo solo | Timeline cinematografica 5-secondi | Nodi Prompt Enhancer |

### **⚡ Funzionalità**

- **Struttura Timeline Cinematografica**: Video 5-secondi con descrizioni secondo per secondo
- **Supporto Multilingua**: Input Italiano/Inglese → Output ottimizzato Inglese
- **Descrizione Scena Professionale**: Direzione stile film inclusi illuminazione, camera, composizione
- **Gestione NSFW**: Filtro contenuti e descrizione appropriati
- **Ottimizzazione WAN 2.2**: Formattato specificamente per migliori risultati generazione video

### **📝 Esempio Formato Output**

```
(At 0 seconds: A young woman stands facing a rack of clothes...)
(At 1 second: The blouse falls to the floor around her feet...)
(At 2 seconds: She reaches out with her right hand...)
(At 3 seconds: She turns her body slightly towards the mirror...)
(At 4 seconds: Lifting the hanger, she holds the dark fabric...)
(At 5 seconds: A subtle, thoughtful expression crosses her face...)
```

### **🔧 Utilizzo**

1. **Per I2V**: Usa preset "🍿 Wan 2.2 I2V" in nodi QwenVL con input immagine
2. **Per T2V**: Usa stile "🍿 Wan 2.2 T2V" in nodi Prompt Enhancer con solo testo
3. **Per Storyboard**: Usa "🍿 Wan Extended Storyboard" per continuità scena senza soluzione di continuità
4. **Per Video Generale**: Usa "🎥 Wan Cinematic Video" per descrizioni scena professionali singole

### **🎨 Best Practices**

- Fornisci input chiaro e descrittivo per migliore interpretazione scena
- Usa direzioni camera e illuminazione specifiche quando possibile
- Includi dettagli umore e atmosfera per risultati cinematografici
- Sfrutta specifiche cinematografia professionale per qualità video ottimale
- Il sistema gestisce automaticamente ottimizzazione timeline per preset WAN 2.2

## **🎬 Integrazione LTX 2.3**

Questa versione include nuovi preset specializzati per **LTX 2.3** generazione video, supportando sia workflow I2V (immagine-a-video) che T2V (testo-a-video) con prompting guide ufficiali.

### **🎯 Prompt LTX 2.3 Disponibili**

| Tipo Prompt | Caso Uso | Input | Output | Posizione |
|:---|:---|:---|:---|:---|
| **🎥 LTX 2.3 NSFW I2V** | Immagine-a-Video | Immagine + Testo | Descrizione cambiamenti | Nodi QwenVL |
| **🎥 LTX 2.3 NSFW T2V** | Testo-a-Video | Testo solo | Descrizione scena completa | Nodi Prompt Enhancer |

### **⚡ Funzionalità**

- **Prompting Guide Ufficiale**: Core Actions, Visual Details, Audio per generazione ottimizzata
- **Supporto Multilingua**: Input in qualsiasi lingua → Output ottimizzato Inglese
- **Formato Semplificato**: Nessuna timeline, singolo paragrafo fluido max 200 parole
- **Descrizione Scena Professionale**: Direzione stile cinematografico inclusi illuminazione, camera, composizione
- **Gestione NSFW**: Supporto completo NSFW per entrambi i preset
- **Ottimizzazione LTX 2.3**: Formattato specificamente per migliori risultati generazione video

### **📝 Esempio Formato Output**

```
A woman in a red dress walks slowly through a sunlit garden, her hands gently brushing against blooming roses as golden afternoon light filters through the leaves, creating dappled patterns on her flowing fabric while the camera follows her graceful movement with a smooth tracking shot.
```

### **🔧 Utilizzo**

1. **Per I2V**: Usa "🎥 LTX 2.3 NSFW I2V" preset in nodi QwenVL con input immagine
2. **Per T2V**: Usa "🎥 LTX 2.3 NSFW T2V" style in nodi Prompt Enhancer con testo solo
3. **Prompting Guide**: Segui Core Actions, Visual Details, Audio per risultati ottimali

### **🎨 Best Practices**

- Descrivi eventi e azioni come si verificano nel tempo
- Includi tutti i dettagli visivi che vuoi apparire nel video
- Descrivi suoni e dialoghi necessari per la scena
- Mantieni descrizioni letterali e precise
- Pensa come un regista cinematografico che descrive una shot list

## **🗺️ Roadmap**

### **✅ Completato (v2.0.7)**

* ✅ Supporto per modelli Qwen3-VL.  
* ✅ Supporto backend GGUF per inferenza più rapida.  
* ✅ Nodi Prompt Enhancer per workflow solo testo.  
* ✅ Integrazione Flash Attention 2 per 2-3x boost performance.  
* ✅ Prompt generazione video WAN 2.2 I2V e T2V.  
* ✅ Preset Storyboard Esteso per continuità scena.  
* ✅ Specifiche cinematografia professionale per tutti preset WAN 2.2.  
* ✅ Branding famiglia WAN e nomi coerenti.  
* ✅ Preset Storyboard Esteso per generazione continuità senza soluzione di continuità.  
* ✅ Modelli abliterated free senza requisiti token.  
* ✅ Logica prompt personalizzata migliorata su tutti i nodi.  
* ✅ Supporto completo generazione contenuti NSFW.  
* ✅ Ordinamento modelli ottimizzato e predefiniti quantizzazione.  
* ✅ Pipeline attention pulita con stabilità SDPA.  
* ✅ Rimossa complessità per migliore affidabilità output modello.  
* ✅ Sistema cache intelligente prompt per ottimizzazione performance.  
* ✅ Modalità Seed Fisso per output stabili indipendentemente da variazioni multimediali.  
* ✅ Cache persistente riavvii ComfyUI.  
* ✅ Aggiornamenti manutenzione codice per compatibilità futura.

## **🙏 Crediti**

* **Qwen Team**: [Alibaba Cloud](https://github.com/QwenLM) - Per sviluppo e open-source potenti modelli Qwen-VL.  
* **ComfyUI**: [comfyanonymous](https://github.com/comfyanonymous/ComfyUI) - Per incredibile e estensibile piattaforma ComfyUI.  
* **llama-cpp-python**: [JamePeng/llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) - Backend GGUF con supporto vision usato da nodi GGUF.  
* **GenorTG**: [GenorTG/ComfyUI-Genor-QwenVL-Mod](https://github.com/GenorTG/ComfyUI-Genor-QwenVL-Mod) - Per innovativi miglioramenti di gestione memoria incluso il parametro `unload_after_run` e ottimizzazioni cache prompt che prevengono errori OOM in workflow multi-nodo.
* **Deaquay**: [Deaquay/ComfyUI-Qwen3.5-Uncensored](https://github.com/Deaquay/ComfyUI-Qwen3.5-Uncensored) - Per la scoperta automatica dei modelli locali (GGUF e HF con supporto extra_model_paths.yaml), rilevamento architettura Qwen3.5, e le correzioni di headroom VRAM e gestione immagini portate in v2.4.
* **Integrazione ComfyUI**: [1038lab](https://github.com/1038lab) - Sviluppatore di questo custom node.

## **👥 Autore**

- **huchukato**
  - 🐙 [GitHub](https://github.com/huchukato)
  - 🐦 [X (Twitter)](https://twitter.com/huchukato)
  - 🎨 [Civitai](https://civitai.com/user/huchukato) - Dai un'occhiata ai miei modelli arte AI!

## **📜 Licenza**

Il codice di questo repository è rilasciato sotto [Licenza GPL-3.0](LICENSE).
