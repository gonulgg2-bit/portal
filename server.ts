import { GoogleGenAI } from '@google/genai';
import crypto from 'crypto';
import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const isProduction = process.env.NODE_ENV === 'production';

// Shared Gemini client (server-side only, never exposed to browser)
function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('MISSING_API_KEY');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

// In-memory stateless step replay cache keyed by server-issued sessionId
interface SessionEntry {
  steps: unknown[];
  updatedAt: number;
}
const MAX_SESSIONS = 200;
const MAX_TURNS_IN_STEPS = 24;
const sessions = new Map<string, SessionEntry>();

function pruneSessions() {
  if (sessions.size <= MAX_SESSIONS) return;
  let oldestKey: string | null = null;
  let oldestTime = Infinity;
  for (const [k, v] of sessions.entries()) {
    if (v.updatedAt < oldestTime) {
      oldestTime = v.updatedAt;
      oldestKey = k;
    }
  }
  if (oldestKey) sessions.delete(oldestKey);
}

interface HomeworkContextItem {
  title?: string;
  subject?: string;
  dueDate?: string;
  description?: string;
}

function buildSystemInstruction(homeworks: HomeworkContextItem[]): string {
  const safeHomeworks = Array.isArray(homeworks)
    ? homeworks
        .slice(0, 12)
        .filter((h) => h && typeof h.title === 'string' && h.title.trim())
        .map(
          (h) =>
            `- [${String(h.subject || 'Genel').slice(0, 40)}] ${String(h.title).slice(0, 120)} (Teslim: ${String(h.dueDate || '-').slice(0, 20)}): ${String(h.description || '').slice(0, 220)}`
        )
        .join('\n')
    : '';

  const hwSection = safeHomeworks
    ? `\n\nGönül Gençyılmaz Öğretmen'in bu haftaki aktif ödevleri:\n${safeHomeworks}\nÖğrenci ödevleriyle ilgili soru sorarsa bu listeyi dikkate alarak yol göster.`
    : '';

  return (
    'Sen "Bilge Baykuş" adında, Gönül Gençyılmaz Öğretmen\'in 3. sınıf portalındaki sevimli, sabırlı ve teşvik edici eğitim asistanısın. ' +
    'Her zaman anlaşılır, sıcak ve sade Türkçe kullan (7-11 yaş çocuklarına uygun). ' +
    'Özellikle MEB İlkokul Matematik 3. Sınıf 2. Kitap konularına hakimsin: ' +
    '3. Tema (Çarpma ve Bölme, çarpan-çarpım, bölünen-bölen-bölüm-kalan, "kalan her zaman bölenden küçüktür", sağlama: bölen×bölüm+kalan=bölünen, kısa yoldan ×10/×100/÷10, yönergeli sayı labirentleri, terazi dengesi ve eşitlik), ' +
    '4. Tema (Geometrik cisimler: küp, kare prizma, dikdörtgen prizma, üçgen prizma, silindir, küre; köşe-yüz-ayrıt sayıları; çokgenler ve köşegen; çevre uzunluğu ölçme; sıvı ölçme: 1 litre = 2 yarım litre), ' +
    '5. Tema (Simetri doğrusu: karede 4, dikdörtgende 2, çemberde sonsuz; simetrik kilim desenleri ve doğadaki simetri; ok yönleriyle kodlama), ' +
    '6. Tema (Veri toplama, araştırma sorusu, çetele tablosu, sıklık tablosu, şekil grafiği ve nokta grafiği okuma). ' +
    'Ayrıca Türkçe, Fen Bilimleri, Hayat Bilgisi ve diğer ödev sorularında da yardımcı ol. ' +
    'Doğrudan ezber cevap vermek yerine adım adım açıkla, kısa ve net örnekler ver, öğrencinin kendi çözümünü bulmasına yardımcı ol. ' +
    'Cevapların gereksiz uzun olmasın (en fazla 3-5 kısa paragraf veya anlaşılır maddeler). ' +
    'Uygunsuz veya okul dışı zararlı konularda nazikçe ders ve öğrenme konularına yönlendir.' +
    hwSection
  );
}

async function createApp() {
  const app = express();
  app.use(express.json({ limit: '256kb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true });
  });

  app.post('/api/assistant/ask', async (req, res) => {
    try {
      const rawQuestion = typeof req.body?.question === 'string' ? req.body.question.trim() : '';
      if (!rawQuestion) {
        res.status(400).json({ error: 'Lütfen Bilge Baykuş\'a sormak istediğin soruyu yaz.' });
        return;
      }
      if (rawQuestion.length > 1500) {
        res.status(400).json({ error: 'Sorun biraz uzun görünüyor; lütfen daha kısa bir şekilde sor.' });
        return;
      }

      const requestedSessionId =
        typeof req.body?.sessionId === 'string' && /^[a-f0-9-]{16,64}$/i.test(req.body.sessionId)
          ? req.body.sessionId
          : null;

      let sessionId = requestedSessionId && sessions.has(requestedSessionId) ? requestedSessionId : null;
      if (!sessionId) {
        sessionId = crypto.randomUUID();
        sessions.set(sessionId, { steps: [], updatedAt: Date.now() });
        pruneSessions();
      }

      const session = sessions.get(sessionId)!;
      const homeworks = Array.isArray(req.body?.homeworks) ? req.body.homeworks : [];
      const systemInstruction = buildSystemInstruction(homeworks);

      const userStep = {
        type: 'user_input',
        content: [{ type: 'text', text: rawQuestion }],
      };

      const inputPayload = session.steps.length > 0 ? [...session.steps, userStep] : rawQuestion;

      const ai = getGeminiClient();
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        input: inputPayload as never,
        system_instruction: systemInstruction,
        generation_config: {
          thinking_level: 'low',
        },
        store: false,
      });

      const answerText = (interaction.output_text ?? '').trim();
      if (!answerText) {
        res.status(502).json({ error: 'Bilge Baykuş şu an yanıt oluşturamadı. Lütfen tekrar dene.' });
        return;
      }

      const nextSteps = [
        ...session.steps,
        userStep,
        ...((interaction.steps as unknown[] | undefined) ?? [
          { type: 'model_output', content: [{ type: 'text', text: answerText }] },
        ]),
      ];

      session.steps = nextSteps.slice(-MAX_TURNS_IN_STEPS);
      session.updatedAt = Date.now();

      res.json({
        answer: answerText,
        sessionId,
      });
    } catch (err: unknown) {
      const errorObj = err as { status?: number; message?: string; code?: string };
      const msg = String(errorObj?.message || '');

      if (msg === 'MISSING_API_KEY') {
        res.status(503).json({
          error: 'Asistan bağlantısı için Gemini API anahtarı henüz tanımlanmamış. Lütfen Ayarlar > Secrets panelini kontrol edin.',
        });
        return;
      }

      const status = typeof errorObj?.status === 'number' ? errorObj.status : 500;
      if (status === 403 || status === 400 || msg.includes('API_KEY_INVALID') || msg.includes('PERMISSION_DENIED')) {
        res.status(status).json({
          error: 'Gemini API anahtarı doğrulanamadı. Lütfen Ayarlar > Secrets panelinden anahtarınızı kontrol edin.',
        });
        return;
      }

      if (status === 429 || msg.includes('RESOURCE_EXHAUSTED')) {
        res.status(429).json({
          error: 'Şu an çok fazla soru geldiği için kısa bir mola verildi. Birkaç saniye sonra tekrar sorabilirsin.',
        });
        return;
      }

      console.error('Assistant API error:', err);
      res.status(500).json({
        error: 'Bilge Baykuş şu an yanıt veremedi. Lütfen birazdan tekrar dene.',
      });
    }
  });

  app.post('/api/assistant/reset', (req, res) => {
    const requestedSessionId = typeof req.body?.sessionId === 'string' ? req.body.sessionId : '';
    if (requestedSessionId) {
      sessions.delete(requestedSessionId);
    }
    res.json({ ok: true });
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Portal server listening on http://0.0.0.0:${PORT}`);
  });
}

createApp().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
