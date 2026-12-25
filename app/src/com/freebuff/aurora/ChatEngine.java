package com.freebuff.aurora;

import android.content.res.AssetFileDescriptor;
import android.content.res.AssetManager;
import android.util.Log;

import org.tensorflow.lite.Interpreter;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/**
 * Aurora2.5-400M-A20M chat engine (MoE, 16 layers, hidden 192).
 * The native engine runs all layers on the CPU (arm64). A TFLite fallback exists for safety.
 */
public final class ChatEngine {
    static { try { System.loadLibrary("aurora"); } catch (Throwable t) { android.util.Log.e("Aurora", "loadLibrary aurora failed", t); } }
    private static final String TAG = "Aurora";
    public static final int D = 192, L = 16, HQ = 4, HD = 64, E = 64, FFN = 664, SH = 256, VOC = 16384, MAXP = 2048;
    public static final int BOS = 0, EOS1 = 1, EOS0 = 0, PAD = 2;
    private static final int W13_BYTES = 1328 * D, S13_OFF = W13_BYTES, S13_BYTES = 1328 * 4;
    private static final int W2_OFF = S13_OFF + S13_BYTES, W2_BYTES = D * FFN, S2_OFF = W2_OFF + W2_BYTES, S2_BYTES = D * 4;
    private static final int EXP_BYTES = S2_OFF + S2_BYTES; // 388544

    public interface Listener {
        void onDelta(String delta);
        void onDone(String stats, boolean stopped);
        void onError(String msg);
        /** Called with the current context usage (prompt + generated tokens) as generation proceeds. */
        default void onContext(int used, int limit) {}
        /** Like onDone, with an extra flag when generation stopped because the context window filled up. */
        default void onDoneInfo(String stats, boolean stopped, boolean contextFull) { onDone(stats, stopped); }
    }

    /** Callback for native token-by-token streaming (invoked on the generate thread). */
    public interface TokenSink {
        void onToken(int id);
    }

    private final Interpreter[] layers;
    private final Interpreter lm;
    private final ChatTokenizer tok;
    // The Java/TFLite fallback state below is only allocated when the native engine is unavailable.
    private float[] tokEmb;
    private float[] routerBias;
    private float[] routerB;
    private AssetFileDescriptor expAfd;
    private FileChannel expCh;
    private MappedByteBuffer expMap;

    // direct buffers for TFLite
    private FloatBuffer bx, bx0, bv1, bz, bcos, bsin, bmask, bhpre, bm, brl, bknew, bvnew, blogits;
    private FloatBuffer[] bkc;
    private FloatBuffer[] bvc;
    private Object[] in;
    private Map<Integer, Object> outMap;
    private float[] xa, x0a, xNext, hp, ma;
    private float[] rl, kNew, vNew;
    private float[] logits;
    private byte[] wbuf;
    private float[] h13;
    private float[] act;
    private Random rnd;

    public volatile boolean cancel;
    public boolean useNative = false;
    private static native boolean nativeInit(AssetManager am, String targetDir);
    private static native void nativeReset();
    private static native void nativeStop();
    private native int[] nativeGenerate(int[] promptIds, int maxNew, float temp, int topK, float topP, float repeatPenalty, TokenSink sink);
    private static native long[] nativeLastTimings();
    private static native long nativeWarmup();
    private static native void nativeSetConfig(int prefillThreads, int decodeThreads, int longPrefillThreads);
    private static native int[] nativeGetConfig();

    /** Request cancellation of an in-flight generation (thread-safe). */
    public void stop() {
        cancel = true;
        try { nativeStop(); } catch (Throwable ig) {}
    }

    public ChatEngine(Interpreter[] layers, Interpreter lm, AssetManager am, ChatTokenizer tok, File filesDir) throws IOException {
        this.layers = layers;
        this.lm = lm;
        this.tok = tok;
        boolean nativeOk = false;
        try {
            nativeOk = nativeInit(am, filesDir.getAbsolutePath());
            android.util.Log.i("Aurora", "nativeInit=" + nativeOk);
        } catch (Throwable t) {
            android.util.Log.e("Aurora", "nativeInit threw", t);
        }
        useNative = nativeOk;
        if (useNative) {
            // Native engine owns all weights/KV cache; skip Java allocations and TFLite fallback setup.
            resetNativeState();
            return;
        }
        if (layers == null || lm == null) {
            throw new IOException("native engine unavailable and no fallback models supplied");
        }
        initJavaFallback(am);
        resetCache();
    }

    private void resetNativeState() {
        tokEmb = null; expAfd = null; expCh = null; expMap = null;
        bx = bx0 = bv1 = bz = bcos = bsin = bmask = bhpre = bm = brl = bknew = bvnew = blogits = null;
        bkc = null; bvc = null; in = null; outMap = null;
        xa = x0a = xNext = hp = ma = null; rl = kNew = vNew = null; logits = null;
        wbuf = null; h13 = null; act = null; rnd = null;
    }

    private void initJavaFallback(AssetManager am) throws IOException {
        routerBias = new float[L * E];
        routerB = new float[L * E];
        bkc = new FloatBuffer[L];
        bvc = new FloatBuffer[L];
        in = new Object[8];
        outMap = new HashMap<>();
        xa = new float[D]; x0a = new float[D]; xNext = new float[D]; hp = new float[D]; ma = new float[D];
        rl = new float[E]; kNew = new float[HD]; vNew = new float[HD];
        logits = new float[VOC];
        wbuf = new byte[EXP_BYTES];
        h13 = new float[2 * FFN];
        act = new float[FFN];
        rnd = new Random();
        tokEmb = new float[VOC * D];
        byte[] raw = readAll(am.open("chat_tok_emb.bin"));
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(tokEmb);
        raw = readAll(am.open("chat_aux.bin"));
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(routerBias, 0, L * E);
        ByteBuffer.wrap(raw, L * E * 4, L * E * 4).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(routerB, 0, L * E);
        expAfd = am.openFd("chat_experts.bin");
        expCh = new FileInputStream(expAfd.getFileDescriptor()).getChannel();
        expMap = expCh.map(FileChannel.MapMode.READ_ONLY, expAfd.getStartOffset(), expAfd.getLength());
        expMap.order(ByteOrder.LITTLE_ENDIAN);

        bx = d(D); bx0 = d(D); bv1 = d(HD); bz = d(HD); bcos = d(32); bsin = d(32); bmask = d(MAXP);
        bhpre = d(D); bm = d(D); brl = d(E); bknew = d(HD); bvnew = d(HD); blogits = d(VOC);
        for (int l = 0; l < L; l++) {
            bkc[l] = d(HD * MAXP);
            bvc[l] = d(MAXP * HD);
        }
        in[0] = bx; in[1] = bx0; in[3] = bcos; in[4] = bsin; in[7] = bmask;
        outMap.put(0, bhpre); outMap.put(1, bm); outMap.put(2, brl); outMap.put(3, bknew); outMap.put(4, bvnew);
    }

    private static FloatBuffer d(int n) {
        return ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
    }

    private static byte[] readAll(InputStream inStream) throws IOException {
        try (InputStream in = inStream) {
            java.io.ByteArrayOutputStream bo = new java.io.ByteArrayOutputStream();
            byte[] b = new byte[1 << 16];
            int n;
            while ((n = in.read(b)) > 0) bo.write(b, 0, n);
            return bo.toByteArray();
        }
    }

    /** Pages in chat weights and warms the runtime (native threads or TFLite); returns elapsed ms (or -1). */
    public long warmup() {
        if (useNative) {
            try { return nativeWarmup(); } catch (Throwable t) { return -1; }
        }
        // Java/TFLite fallback: run a short real generation with the default sampling settings
        // so the model graphs, expert weight reads and sampling path are all warm.
        long t0 = System.currentTimeMillis();
        try {
            List<String[]> msgs = new ArrayList<>();
            msgs.add(new String[]{"user", "Hello"});
            generate(msgs, 8, 0.7f, 40, new Listener() {
                public void onDelta(String delta) {}
                public void onDone(String stats, boolean stopped) {}
                public void onError(String msg) {}
            });
            return System.currentTimeMillis() - t0;
        } catch (Throwable t) {
            Log.e(TAG, "CHAT WARMUP FAILED", t);
            return -1;
        }
    }

    /** Applies thread settings: prefill (128 tokens or less), decode, long prefill (over 128 tokens). No effect on the fallback engine. */
    public void applyTuning(int prefillThreads, int decodeThreads, int longPrefillThreads) {
        if (!useNative) return;
        try { nativeSetConfig(prefillThreads, decodeThreads, longPrefillThreads); } catch (Throwable t) { Log.e(TAG, "applyTuning failed", t); }
    }

    /** Current thread settings as {prefill, decode, longPrefill}. */
    public int[] getTuning() {
        if (!useNative) return new int[]{4, 4, 4};
        try {
            int[] c = nativeGetConfig();
            if (c != null && c.length >= 3) return c;
        } catch (Throwable ig) {}
        return new int[]{4, 4, 4};
    }

    public void resetCache() {
        for (int l = 0; l < L; l++) {
            bkc[l].clear(); for (int i = 0; i < HD * MAXP; i++) bkc[l].put(i, 0f);
            bvc[l].clear(); for (int i = 0; i < MAXP * HD; i++) bvc[l].put(i, 0f);
        }
        bmask.clear(); for (int i = 0; i < MAXP; i++) bmask.put(i, 0f);
        bv1.put(0, 0f);
        pos = 0;
    }

    private int pos = 0;
    private long tLayer = 0, tLm = 0, tExp = 0, tCopy = 0, tRoute = 0;

    private static float sc(byte[] b, int o) {
        return Float.intBitsToFloat((b[o] & 255) | ((b[o + 1] & 255) << 8) | ((b[o + 2] & 255) << 16) | ((b[o + 3] & 255) << 24));
    }

    /** out[d] += w * Expert_e(rms_input m). */
    private void expert(int layer, int e, float[] m, float[] out, float w) {
        expMap.position((layer * E + e) * EXP_BYTES);
        expMap.get(wbuf, 0, EXP_BYTES);
        byte[] b = wbuf;
        float[] h = h13;
        for (int r = 0; r < 2 * FFN; r++) {
            int o = r * D;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int j = 0;
            for (; j + 3 < D; j += 4) {
                s0 += b[o + j] * m[j];
                s1 += b[o + j + 1] * m[j + 1];
                s2 += b[o + j + 2] * m[j + 2];
                s3 += b[o + j + 3] * m[j + 3];
            }
            for (; j < D; j++) s0 += b[o + j] * m[j];
            h[r] = ((s0 + s1) + (s2 + s3)) * sc(b, S13_OFF + r * 4);
        }
        float[] a = act;
        for (int r = 0; r < FFN; r++) {
            float g = h[r], u = h[r + FFN];
            a[r] = (g / (1f + (float) Math.exp(-g))) * u;
        }
        for (int r = 0; r < D; r++) {
            int o = W2_OFF + r * FFN;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int j = 0;
            for (; j + 3 < FFN; j += 4) {
                s0 += b[o + j] * a[j];
                s1 += b[o + j + 1] * a[j + 1];
                s2 += b[o + j + 2] * a[j + 2];
                s3 += b[o + j + 3] * a[j + 3];
            }
            for (; j < FFN; j++) s0 += b[o + j] * a[j];
            out[r] += w * ((s0 + s1) + (s2 + s3)) * sc(b, S2_OFF + r * 4);
        }
    }

    private int sample(float temp, int topK) {
        if (temp <= 0.01f) {
            int best = 0; float bv = logits[0];
            for (int i = 1; i < VOC; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
            return best;
        }
        int k = Math.max(1, Math.min(topK, VOC));
        int[] ids = new int[k];
        float[] vals = new float[k];
        int cnt = 0;
        float invT = 1f / temp;
        for (int i = 0; i < VOC; i++) {
            if (i == PAD) continue;
            float v = logits[i];
            if (cnt < k) {
                ids[cnt] = i; vals[cnt] = v; cnt++;
                int j = cnt - 1;
                while (j > 0 && vals[j] > vals[j - 1]) {
                    float tv = vals[j]; vals[j] = vals[j - 1]; vals[j - 1] = tv;
                    int ti = ids[j]; ids[j] = ids[j - 1]; ids[j - 1] = ti;
                    j--;
                }
            } else if (v > vals[k - 1]) {
                ids[k - 1] = i; vals[k - 1] = v;
                int j = k - 1;
                while (j > 0 && vals[j] > vals[j - 1]) {
                    float tv = vals[j]; vals[j] = vals[j - 1]; vals[j - 1] = tv;
                    int ti = ids[j]; ids[j] = ids[j - 1]; ids[j - 1] = ti;
                    j--;
                }
            }
        }
        double[] p = new double[cnt];
        double mx = -1e30;
        for (int i = 0; i < cnt; i++) {
            double c = 30.0 * Math.tanh(vals[i] / 30.0);
            p[i] = c * invT;
            if (p[i] > mx) mx = p[i];
        }
        double sum = 0;
        for (int i = 0; i < cnt; i++) { p[i] = Math.exp(p[i] - mx); sum += p[i]; }
        double r = rnd.nextDouble() * sum, acc = 0;
        for (int i = 0; i < cnt; i++) { acc += p[i]; if (r <= acc) return ids[i]; }
        return ids[cnt - 1];
    }

    /** Run the model for one token at position pos; fills logits (raw, no softcap). */
    private void step(int tid) {
        int p = pos;
        if (p >= MAXP - 1) throw new IllegalStateException("context full");
        int eoff = tid * D;
        for (int i = 0; i < D; i++) { xa[i] = tokEmb[eoff + i]; x0a[i] = xa[i]; bx.put(i, xa[i]); bx0.put(i, xa[i]); }
        double inv = 1.0;
        for (int j = 0; j < 32; j++) {
            double ang = p * Math.pow(10000.0, -2.0 * j / HD);
            bcos.put(j, (float) Math.cos(ang));
            bsin.put(j, (float) Math.sin(ang));
        }
        if (p > 0) bmask.put(p - 1, 1f);
        for (int l = 0; l < L; l++) {
            in[2] = l == 0 ? bz : bv1;
            in[5] = bkc[l];
            in[6] = bvc[l];
            bhpre.position(0); bm.position(0); brl.position(0); bknew.position(0); bvnew.position(0);
            bx.position(0); bx0.position(0); bcos.position(0); bsin.position(0); bmask.position(0);
            bkc[l].position(0); bvc[l].position(0);
            ((FloatBuffer) in[2]).position(0);
            long tl0 = System.nanoTime();
            layers[l].runForMultipleInputsOutputs(in, outMap);
            tLayer += System.nanoTime() - tl0;
            long tr0 = System.nanoTime();
            for (int i = 0; i < D; i++) { hp[i] = bhpre.get(i); ma[i] = bm.get(i); }
            for (int i = 0; i < E; i++) rl[i] = brl.get(i);
            for (int i = 0; i < HD; i++) {
                kNew[i] = bknew.get(i);
                vNew[i] = bvnew.get(i);
            }
            for (int d = 0; d < HD; d++) {
                bkc[l].put(d * MAXP + p, kNew[d]);
                bvc[l].put(p * HD + d, vNew[d]);
            }
            if (l == 0) for (int d = 0; d < HD; d++) bv1.put(d, vNew[d]);
            // router (float32)
            double[] pr = new double[E];
            double mx = -1e30;
            int t1 = 0, t2 = 1;
            float bv1_ = -1e30f, bv2_ = -1e30f;
            for (int e = 0; e < E; e++) {
                double v = rl[e];
                double pe = v + routerB[l * E + e];
                if (pe > mx) mx = pe;
                pr[e] = v;
                float biased = rl[e] + routerBias[l * E + e];
                if (biased > bv1_) { bv2_ = bv1_; t2 = t1; bv1_ = biased; t1 = e; }
                else if (biased > bv2_) { bv2_ = biased; t2 = e; }
            }
            double sum = 0;
            for (int e = 0; e < E; e++) { pr[e] = Math.exp(rl[e] - mx); sum += pr[e]; }
            double g1 = pr[t1] / sum, g2 = pr[t2] / sum;
            double gs = g1 + g2;
            if (gs < 1e-20) gs = 1e-20;
            g1 /= gs; g2 /= gs;
            tRoute += System.nanoTime() - tr0;
            for (int i = 0; i < D; i++) xNext[i] = hp[i];
            long te0 = System.nanoTime();
            expert(l, t1, ma, xNext, (float) g1);
            expert(l, t2, ma, xNext, (float) g2);
            tExp += System.nanoTime() - te0;
            for (int i = 0; i < D; i++) { xa[i] = xNext[i]; bx.put(i, xa[i]); }
        }
        pos = p + 1;
        Map<Integer, Object> lmOut = new HashMap<>();
        lmOut.put(0, blogits);
        bx.position(0); blogits.position(0);
        long tm0 = System.nanoTime();
        lm.runForMultipleInputsOutputs(new Object[]{bx}, lmOut);
        for (int i = 0; i < VOC; i++) logits[i] = blogits.get(i);
        tCopy += System.nanoTime() - tm0;
    }

    public static String buildPrompt(List<String[]> msgs) {
        StringBuilder sb = new StringBuilder();
        for (String[] m : msgs) {
            String role = m[0], content = m[1] == null ? "" : m[1].trim();
            if (role.equals("user")) sb.append("User: ").append(content).append("\n");
            else if (role.equals("assistant")) sb.append("Assistant: ").append(content).append("\n");
            else if (role.equals("system")) { if (!content.isEmpty()) sb.append("System: ").append(content).append("\n"); }
        }
        sb.append("Assistant:");
        return sb.toString();
    }

    public void generate(List<String[]> msgs, int maxNew, float temp, int topK, Listener lis) {
        generate(msgs, maxNew, temp, topK, 1.0f, 1.0f, lis);
    }

    /** maxNew <= 0 means unlimited: generate until EOS or the context window is full. */
    public void generate(List<String[]> msgs, int maxNew, float temp, int topK,
                         float topP, float repeatPenalty, Listener lis) {
        try {
            cancel = false;
            String prompt = buildPrompt(msgs);
            List<Integer> ids = new ArrayList<>();
            ids.add(BOS);
            ids.addAll(tok.encode(prompt));
            final int maxTotal = MAXP - 1;
            // Trim oldest tokens only if the prompt alone does not fit the context window.
            if (ids.size() > maxTotal) {
                int drop = ids.size() - maxTotal;
                List<Integer> trimmed = new ArrayList<>(maxTotal);
                trimmed.add(BOS);
                trimmed.addAll(ids.subList(1 + drop, ids.size()));
                ids = trimmed;
                Log.i(TAG, "CHAT prompt trimmed by " + drop + " tokens");
            }
            final int promptTokens = ids.size();
            final int remaining = maxTotal - promptTokens;
            final boolean unlimited = maxNew <= 0;
            final int requested = unlimited ? remaining : Math.min(maxNew, remaining);

            if (useNative) {
                final StringBuilder full = new StringBuilder();
                final ChatTokenizer.Stream stream = new ChatTokenizer.Stream();
                final int[] genCount = {0};
                if (remaining <= 0) {
                    String stats = String.format(Locale.US, "0.0 tok/s | 0 tokens | ctx %d/%d", promptTokens, maxTotal);
                    Log.i(TAG, "CHAT DONE (native) " + stats + " context full before generation");
                    lis.onContext(promptTokens, maxTotal);
                    lis.onDoneInfo(stats, false, true);
                    return;
                }
                int[] promptArr = new int[ids.size()];
                for (int i = 0; i < ids.size(); i++) promptArr[i] = ids.get(i);
                lis.onContext(promptTokens, maxTotal);
                TokenSink sink = new TokenSink() {
                    @Override public void onToken(int nid) {
                        if (cancel) return;
                        genCount[0]++;
                        String d = stream.push(nid, tok);
                        if (!d.isEmpty()) { full.append(d); lis.onDelta(d); }
                        lis.onContext(promptTokens + genCount[0], maxTotal);
                    }
                };
                int[] out = nativeGenerate(promptArr, requested, temp, topK, topP, repeatPenalty, sink);
                long[] tm = nativeLastTimings();
                if (tm == null || tm.length < 4) tm = new long[]{0, 0, promptTokens, 0};
                if (out == null) throw new RuntimeException("nativeGenerate returned null");
                // Defensive: stream any tokens the sink did not see (e.g. callback unavailable).
                for (int i = genCount[0]; i < out.length; i++) {
                    int nid = out[i];
                    if (nid == EOS1 || nid == EOS0) break;
                    genCount[0]++;
                    String d = stream.push(nid, tok);
                    if (!d.isEmpty()) { full.append(d); lis.onDelta(d); }
                }
                String tail = stream.flush(tok);
                if (!tail.isEmpty()) { full.append(tail); lis.onDelta(tail); }
                int gen = genCount[0];
                boolean stopped = cancel;
                boolean hitEos = out.length < requested;
                boolean contextFull = !stopped && !hitEos && (promptTokens + gen) >= maxTotal;
                long prefillMs = Math.round(tm[0] / 1e6);
                long decMs = Math.round(tm[1] / 1e6);
                double tps = gen > 0 && tm[1] > 0 ? gen * 1e9 / (double) tm[1] : 0;
                String stats = String.format(Locale.US,
                        "%.1f tok/s | %d tokens | ctx %d/%d | prefill %d tok in %d ms | decode %d tok in %d ms (%.0f ms/tok)",
                        tps, gen, promptTokens + gen, maxTotal,
                        promptTokens, prefillMs, gen, decMs, gen > 0 ? decMs / (double) gen : 0.0);
                Log.i(TAG, "CHAT DONE (native) " + stats + " stopped=" + stopped + " contextFull=" + contextFull + " text=[" + full + "]");
                lis.onContext(promptTokens + gen, maxTotal);
                lis.onDoneInfo(stats, stopped, contextFull);
                return;
            }

            // ---- Java/TFLite fallback path ----
            int req = Math.max(1, requested);
            resetCache();
            tLayer = tLm = tExp = tCopy = tRoute = 0;
            long t0 = System.currentTimeMillis();
            for (int i = 0; i < ids.size(); i++) {
                if (cancel) break;
                step(ids.get(i));
            }
            long prefillMs = System.currentTimeMillis() - t0;
            lis.onContext(promptTokens, maxTotal);
            ChatTokenizer.Stream stream = new ChatTokenizer.Stream();
            int gen = 0;
            StringBuilder full = new StringBuilder();
            long d0 = System.currentTimeMillis();
            boolean stopped = cancel;
            boolean hitEos = false;
            if (!stopped && remaining > 0) {
                while (gen < req && pos < maxTotal) {
                    if (cancel) { stopped = true; break; }
                    int nid = sample(temp, topK);
                    if (nid == EOS1 || nid == EOS0) { hitEos = true; break; }
                    gen++;
                    String d = stream.push(nid, tok);
                    if (!d.isEmpty()) { full.append(d); lis.onDelta(d); }
                    lis.onContext(promptTokens + gen, maxTotal);
                    if (gen >= req || pos >= maxTotal) break;
                    step(nid);
                }
            }
            String tail = stream.flush(tok);
            if (!tail.isEmpty()) { full.append(tail); lis.onDelta(tail); }
            long decMs = System.currentTimeMillis() - d0;
            double tps = gen > 0 && decMs > 0 ? gen * 1000.0 / decMs : 0;
            boolean contextFull = !stopped && !hitEos && (promptTokens + gen) >= maxTotal;
            String stats = String.format(Locale.US,
                    "%.1f tok/s | %d tokens | ctx %d/%d | prefill %d tok in %d ms | decode %d tok in %d ms (%.0f ms/tok)",
                    tps, gen, promptTokens + gen, maxTotal,
                    promptTokens, prefillMs, gen, decMs, gen > 0 ? decMs / (double) gen : 0.0);
            Log.i(TAG, String.format(Locale.US, "CHAT TIMING layer=%.0fms exp=%.0fms route=%.0fms lm=%.0fms perToken=%.1fms",
                    tLayer / 1e6, tExp / 1e6, tRoute / 1e6, tCopy / 1e6, (tLayer + tExp + tRoute + tCopy) / 1e6 / Math.max(1, promptTokens + gen)));
            Log.i(TAG, "CHAT DONE " + stats + " stopped=" + stopped + " contextFull=" + contextFull + " text=[" + full + "]");
            lis.onContext(promptTokens + gen, maxTotal);
            lis.onDoneInfo(stats, stopped, contextFull);
        } catch (Throwable t) {
            Log.e(TAG, "CHAT FAILED", t);
            lis.onError(String.valueOf(t));
        }
    }
}
