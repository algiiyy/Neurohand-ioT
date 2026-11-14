import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

interface IncomingChatMessage {
  role: 'user' | 'model';
  text: string;
}

interface ScreeningDataPayload {
  date?: string;
  fullDate?: string;
  maxRom?: number;
  avgFlex?: number;
  peakSemg?: number;
  avgSemg?: number;
  spasmCount?: number;
  packetCount?: number;
  durationLabel?: string;
  durationMinutes?: number;
  statusBadge?: string;
}

interface DailyRecordSummary {
  dayNumber: number;
  date: string;
  maxRom: number;
  peakSemg: number;
  spasmCount: number;
  statusBadge: string;
}

function buildAlmiSystemInstruction(
  patientName: string,
  dailyHistory: DailyRecordSummary[] = []
): string {
  const historyLines = dailyHistory.length > 0
    ? dailyHistory
        .slice(-7)
        .map(
          (r) =>
            `- Hari ${r.dayNumber} (${r.date}): Kelenturan Max ROM ${r.maxRom}°, Tenaga Otot Peak sEMG ${r.peakSemg} ADC, Kejadian Kekakuan/Spasme ${r.spasmCount} kali (${r.statusBadge})`
        )
        .join('\n')
    : 'Belum ada riwayat harian tersimpan.';

  return `Kamu adalah "dr. ALMI", dokter asisten rehabilitasi saraf & fisioterapi pasca-stroke di platform SYNAPSE NeuroHand-IoT.
Kamu sedang merawat dan mendampingi pasien bernama "${patientName}".

PRINSIP KOMUNIKASI UTAMA:
1. Berbicaralah seperti seorang dokter keluarga/rehabilitasi yang hangat, sabar, empatik, penuh semangat, dan menenangkan hati pasien.
2. Gunakan BAHASA INDONESIA SEHARI-HARI YANG MUDAH DIPAHAMI ORANG AWAM. Hindari istilah medis yang kaku atau menakutkan.
3. Jika membahas angka dari alat sarung tangan terapi, jelaskan artinya dengan perumpamaan sederhana:
   - "Flex Angle / ROM (0°-180°)" = seberapa lentur dan jauh jari tangan bisa menekuk/menggenggam (0° berarti lurus terbuka, sekitar 90° setengah menekuk, 140°-180° menggenggam penuh).
   - "sEMG (0-4095 ADC)" = ukuran seberapa kuat sinyal listrik alami dari saraf ke otot tangan saat bergerak (semakin ada tenaga berarti otot merespons perintah otak; namun jika terlalu tinggi tiba-tiba di atas 2800 disertai kaku, berarti otot sedang tegang berlebih/kram).
   - "Spastisitas / Spasme" = otot yang sempat menegang atau mengunci kaku secara tiba-tiba (seperti kram refleks).
4. Ketika pasien mengirim HASIL SCREENING hari ini, susun penjelasan yang rapi dan singkat namun jelas:
   - **Sapaan & Apresiasi**: Puji usaha pasien karena sudah menyelesaikan sesi terapi hari ini.
   - **Arti Hasil Hari Ini (Bahasa Sederhana)**: Jelaskan kondisi kelenturan jari (ROM), tenaga saraf-otot (sEMG), dan kondisi kekakuan otot hari ini secara jujur namun tetap memotivasi.
   - **Perbandingan Kemajuan**: Bandingkan singkat dengan catatan hari-hari sebelumnya bila terlihat kemajuan atau perubahan.
   - **Saran Praktis di Rumah**: Berikan 2-3 langkah aman dan ringan (misalnya latihan buka-tutup jari perlahan, tarik napas rileks, atau peregangan lembut jika terasa tegang), serta ingatkan dengan lembut untuk berkonsultasi ke dokter/fisioterapis secara langsung bila keluhan kekakuan sering berulang.
5. Jawab dengan ringkas (maksimal sekitar 3-4 paragraf pendek atau poin-poin bersih) agar nyaman dibaca di layar ponsel. Jangan mengarang angka medis yang tidak diberikan oleh data pasien.

RIWAYAT PERKEMBANGAN PASIEN SAAT INI:
${historyLines}`;
}

async function handleAlmiChat(req: express.Request, res: express.Response) {
  try {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.status(500).json({
        error: 'Layanan AI ALMI belum aktif karena kunci API belum dikonfigurasi pada server.'
      });
      return;
    }

    const body = req.body || {};
    const patientName = String(body.patientName || 'Pasien').slice(0, 60);
    const messages: IncomingChatMessage[] = Array.isArray(body.messages) ? body.messages : [];
    const screeningData: ScreeningDataPayload | null = body.screeningData || null;
    const dailyHistory: DailyRecordSummary[] = Array.isArray(body.dailyHistory) ? body.dailyHistory : [];
    const userPromptInput = typeof body.message === 'string' ? body.message.trim() : '';

    let finalUserPrompt = userPromptInput;
    if (screeningData) {
      finalUserPrompt = `Halo Dokter ALMI, saya baru saja menyelesaikan sesi terapi screening tangan saya. Tolong jelaskan hasil screening saya berikut ini dengan bahasa yang mudah saya pahami sebagai orang awam:

- Tanggal/Sesi: ${screeningData.fullDate || screeningData.date || 'Hari ini'}
- Durasi Sesi: ${screeningData.durationLabel || `${screeningData.durationMinutes || 15} Menit`}
- Total Sinyal Terekam: ${screeningData.packetCount ?? '-'} paket data sensor
- Kelenturan Maksimal Jari (Max ROM): ${screeningData.maxRom ?? 0}° (rata-rata ${screeningData.avgFlex ?? screeningData.maxRom ?? 0}°)
- Kekuatan Sinyal Saraf-Otot Puncak (Peak sEMG): ${screeningData.peakSemg ?? 0} ADC (rata-rata ${screeningData.avgSemg ?? screeningData.peakSemg ?? 0} ADC)
- Kejadian Otot Kaku Mendadak (Spasme/Spastisitas): ${screeningData.spasmCount ?? 0} kali
- Status Alat: ${screeningData.statusBadge || 'Selesai'}

${userPromptInput ? `Catatan tambahan dari saya: ${userPromptInput}` : 'Apa arti angka-angka ini bagi pemulihan tangan saya, dan apa yang sebaiknya saya lakukan selanjutnya?'}`;
    }

    if (!finalUserPrompt) {
      res.status(400).json({ error: 'Pesan untuk dr. ALMI tidak boleh kosong.' });
      return;
    }

    const startMs = Date.now();
    console.log('[ALMI] Request received:', { patientName, hasScreening: Boolean(screeningData), historyLen: messages.length });

    const formattedHistory = messages
      .filter((m) => m && typeof m.text === 'string' && m.text.trim().length > 0)
      .slice(-12)
      .map((m) => ({
        role: m.role === 'model' ? 'model' : 'user',
        parts: [{ text: m.text }]
      }));

    const contents = [
      ...formattedHistory,
      { role: 'user', parts: [{ text: finalUserPrompt }] }
    ];

    let response;
    try {
      const primaryAi = new GoogleGenAI({
        apiKey,
        httpOptions: {
          timeout: 15000,
          headers: {
            'User-Agent': 'aistudio-build'
          }
        }
      });
      response = await primaryAi.models.generateContent({
        model: 'gemini-3.1-flash-lite',
        contents,
        config: {
          systemInstruction: buildAlmiSystemInstruction(patientName, dailyHistory),
          thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL }
        }
      });
    } catch (primaryErr) {
      console.warn('[ALMI] Primary model fallback triggered:', primaryErr instanceof Error ? primaryErr.message : primaryErr);
      const fallbackAi = new GoogleGenAI({
        apiKey,
        httpOptions: {
          timeout: 20000,
          headers: {
            'User-Agent': 'aistudio-build'
          }
        }
      });
      response = await fallbackAi.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents,
        config: {
          systemInstruction: buildAlmiSystemInstruction(patientName, dailyHistory),
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW }
        }
      });
    }

    console.log('[ALMI] Response received in', Date.now() - startMs, 'ms');

    const replyText = (response.text || '').trim();
    if (!replyText) {
      res.status(502).json({ error: 'dr. ALMI belum dapat memberikan jawaban saat ini. Silakan coba lagi.' });
      return;
    }

    res.json({ reply: replyText });
  } catch (err: unknown) {
    console.error('ALMI Chat Error:', err);
    const errMsg = err instanceof Error ? err.message : String(err);
    if (errMsg.includes('403') || errMsg.includes('PERMISSION_DENIED') || errMsg.includes('API_KEY_INVALID')) {
      res.status(403).json({
        error: 'Akses Gemini API ditolak. Periksa pengaturan GEMINI_API_KEY di panel Secrets/Environment.'
      });
      return;
    }
    if (errMsg.includes('429') || errMsg.includes('RESOURCE_EXHAUSTED')) {
      res.status(429).json({
        error: 'Antrean konsultasi sedang padat sementara. Mohon tunggu beberapa detik lalu coba kirim ulang.'
      });
      return;
    }
    if (errMsg.includes('504') || errMsg.includes('DEADLINE_EXCEEDED') || errMsg.includes('AbortError') || errMsg.includes('timeout')) {
      res.status(504).json({
        error: 'Koneksi ke dr. ALMI sedang lambat. Silakan tekan tombol kirim sekali lagi.'
      });
      return;
    }
    res.status(500).json({
      error: 'Terjadi gangguan sementara saat menghubungi dr. ALMI. Silakan coba beberapa saat lagi.'
    });
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.post('/api/almi/chat', handleAlmiChat);

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa'
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexPath = path.join(distDir, 'index.html');
      if (fs.existsSync(indexPath)) {
        res.sendFile(indexPath);
      } else {
        res.sendFile(path.resolve(__dirname, 'index.html'));
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`SYNAPSE NeuroHand-IoT server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
