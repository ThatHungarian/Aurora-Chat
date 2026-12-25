package com.freebuff.aurora;

import android.app.Activity;
import android.content.ContentValues;
import android.content.Intent;
import android.content.res.AssetFileDescriptor;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.util.Base64;
import android.util.Log;
import android.view.View;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.webkit.JavascriptInterface;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.NeuronDelegate;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

public class MainActivity extends Activity {
    private static final String TAG = "Aurora";
    private static final int T = 192, D = 512, LAT = 128, HW = 16, STEPS_MAX = 50;
    private static final int CHAT_LAYERS = 16;
    private static final String MARKER = "setup_v2.done";
    private static final String IMAGE_CPU_FALLBACK_MARKER = "image_cpu_fallback.done";
    private static final double[] SINUS_F = new double[128];
    static { for (int j = 0; j < 128; j++) SINUS_F[j] = Math.exp(-Math.log(10000.0) * j / 128.0); }

    private WebView web;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final AtomicBoolean busy = new AtomicBoolean(false);
    private final AtomicBoolean ready = new AtomicBoolean(false);
    private final Object loadLock = new Object();
    private boolean loading = false;
    private Tokenizer tokenizer;

    private float[] tokEmb;          // [16384 * 512]
    private float[] nullFeat;        // flat [192 * 512]
    private float[] bnMean, bnVar;   // [128]

    private static final class Model {
        Interpreter it;
        NeuronDelegate del;
        AssetFileDescriptor afd;
        FileChannel ch;
        String asset;
        String backend;
        long openMs;
    }

    private Model textModel, prepModel, vaeModel;
    private Model[] denModels;
    private Model[] chatLayerModels;
    private Model chatLmModel;
    private ChatTokenizer chatTok;
    private ChatEngine chat;
    private boolean prepCondFirst;
    private String denBackend = "CPU";
    private String chatBackend = "CPU";
    private Bitmap lastBitmap;
    private int lastSeed;
    private static final int REQ_PROMPT_FILE = 4711;
    private volatile boolean batchActive = false;
    private volatile boolean batchCancel = false;
    private volatile Throwable batchPipelineError = null;
    private volatile int batchIndex = 0, batchTotal = 0;
    private volatile int pendingBatchSteps = 8;

    // Image tensors live in direct ByteBuffers so TFLite reads/writes them with a single copy
    // instead of converting multi-dimensional Java arrays element by element at every model call.
    private ByteBuffer textXBuf, textMaskBuf, text2Buf, textOutBuf, mask2Buf, condBuf, modBuf;
    private ByteBuffer zinBuf, hs0Buf, hs1Buf, hmidBuf, vBuf, packedBuf, imgOutBuf;
    private float[] zLat;             // flat [128 * 256] latent
    private int[] imgPx;
    private Object[] imgTextIn, imgDen0In, imgDen1In, imgDen2In, imgDen3In, imgVaeIn;
    private final java.util.Map<Integer, Object> modelOuts = new java.util.HashMap<>();

    private static ByteBuffer directFloats(int n) {
        return ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder());
    }

    private static ByteBuffer sliceFloats(ByteBuffer base, int off, int n) {
        ByteBuffer d = base.duplicate();
        d.position(off * 4);
        d.limit((off + n) * 4);
        return d.slice().order(ByteOrder.nativeOrder());
    }

    private void initImageBuffers() {
        int NN = HW * HW;                 // 256 spatial tokens
        int hN = 2 * NN * D;              // 262144 floats: [2, 256, 512]
        int hsN = 7 * hN;                 // [7, 2, 256, 512]
        textXBuf = directFloats(T * D);
        textMaskBuf = directFloats(T);
        text2Buf = directFloats(2 * T * D);
        textOutBuf = sliceFloats(text2Buf, 0, T * D);
        FloatBuffer t2 = text2Buf.asFloatBuffer();
        t2.position(T * D);
        t2.put(nullFeat);                 // batch 1 = null prompt features
        mask2Buf = directFloats(2 * T);
        FloatBuffer m2 = mask2Buf.asFloatBuffer();
        for (int t = 0; t < T; t++) m2.put(T + t, 1f);
        condBuf = directFloats(2 * D);
        modBuf = directFloats(2 * 6 * D);
        zinBuf = directFloats(2 * LAT * NN);
        hs0Buf = directFloats(hsN);
        hs1Buf = directFloats(hsN);
        hmidBuf = directFloats(hN);
        vBuf = directFloats(2 * LAT * NN);
        packedBuf = directFloats(32 * 32 * 32);
        imgOutBuf = directFloats(256 * 256 * 3);
        zLat = new float[LAT * NN];
        imgPx = new int[256 * 256];

        imgTextIn = new Object[]{textXBuf, textMaskBuf};
        imgDen0In = new Object[]{zinBuf, modBuf, text2Buf, mask2Buf};
        imgDen1In = new Object[]{sliceFloats(hs0Buf, 0, hN), modBuf, text2Buf, mask2Buf};
        imgDen2In = new Object[]{sliceFloats(hs1Buf, 0, hN), modBuf, text2Buf, mask2Buf,
                sliceFloats(hs1Buf, 6 * hN, hN), sliceFloats(hs1Buf, 5 * hN, hN), sliceFloats(hs1Buf, 4 * hN, hN),
                sliceFloats(hs1Buf, 3 * hN, hN), sliceFloats(hs1Buf, 2 * hN, hN), sliceFloats(hs1Buf, 1 * hN, hN)};
        imgDen3In = new Object[]{hmidBuf, modBuf, text2Buf, mask2Buf,
                sliceFloats(hs0Buf, 6 * hN, hN), sliceFloats(hs0Buf, 5 * hN, hN), sliceFloats(hs0Buf, 4 * hN, hN),
                sliceFloats(hs0Buf, 3 * hN, hN), sliceFloats(hs0Buf, 2 * hN, hN), sliceFloats(hs0Buf, 1 * hN, hN), condBuf};
        imgVaeIn = new Object[]{packedBuf};
    }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        Window w = getWindow();
        w.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        w.setStatusBarColor(Color.parseColor("#F7F7F8"));
        w.setNavigationBarColor(Color.parseColor("#F7F7F8"));
        if (Build.VERSION.SDK_INT >= 30) {
            try {
                WindowInsetsController ic = w.getInsetsController();
                if (ic != null) {
                    ic.setSystemBarsAppearance(WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
                                    | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS,
                            WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
                                    | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS);
                }
            } catch (Throwable ig) {}
        }
        web = new WebView(this);
        web.setBackgroundColor(Color.parseColor("#F7F7F8"));
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);
        web.addJavascriptInterface(new Bridge(), "Aurora");
        android.widget.FrameLayout root = new android.widget.FrameLayout(this);
        root.setBackgroundColor(Color.parseColor("#F7F7F8"));
        root.addView(web, new android.widget.FrameLayout.LayoutParams(
                android.view.ViewGroup.LayoutParams.MATCH_PARENT, android.view.ViewGroup.LayoutParams.MATCH_PARENT));
        root.setOnApplyWindowInsetsListener((v, ins) -> {
            int bottom = ins.getSystemWindowInsetBottom();
            if (Build.VERSION.SDK_INT >= 30) {
                bottom = Math.max(bottom, ins.getInsets(WindowInsets.Type.ime()).bottom);
            }
            v.setPadding(0, ins.getSystemWindowInsetTop(), 0, bottom);
            return ins;
        });
        setContentView(root);
        web.loadUrl("file:///android_asset/index.html");
        if (new File(getFilesDir(), MARKER).exists()) {
            startLoad();
        }
        // otherwise the page shows the first-run setup popup and calls Aurora.startSetup()
    }

    private void startLoad() {
        synchronized (loadLock) {
            if (loading || ready.get()) return;
            loading = true;
        }
        new Thread(this::loadAll, "aurora-load").start();
    }

    private void progressLoad(float frac, String label, String detail) {
        final String js = "window.onLoadProgress(" + frac + "," + JSONObject.quote(label) + "," + JSONObject.quote(detail) + ")";
        ui.post(() -> web.evaluateJavascript(js, null));
    }

    // ---------------- asset helpers ----------------
    private float[] readFloats(String name) throws IOException {
        // Map the uncompressed asset directly instead of copying it through a byte array.
        try (AssetFileDescriptor afd = getAssets().openFd(name);
             FileInputStream fis = new FileInputStream(afd.getFileDescriptor());
             FileChannel ch = fis.getChannel()) {
            MappedByteBuffer mb = mapAsset(afd, ch);
            float[] out = new float[mb.remaining() / 4];
            mb.asFloatBuffer().get(out);
            return out;
        }
    }

    private MappedByteBuffer mapAsset(AssetFileDescriptor afd, FileChannel ch) throws IOException {
        MappedByteBuffer mb = ch.map(FileChannel.MapMode.READ_ONLY, afd.getStartOffset(), afd.getLength());
        mb.order(ByteOrder.nativeOrder());
        return mb;
    }

    private Model loadModel(String asset, String cacheName, String compileOptions, boolean useNpu) throws IOException {
        Model m = new Model();
        long t0 = System.currentTimeMillis();
        m.asset = asset;
        m.afd = getAssets().openFd(asset);
        m.ch = new FileInputStream(m.afd.getFileDescriptor()).getChannel();
        boolean npuOk = false;
        try {
            if (!useNpu) throw new RuntimeException("CPU selected");
            File cache = new File(getFilesDir(), "npu-" + cacheName);
            if (!cache.exists()) cache.mkdirs();
            Log.i(TAG, "NPU compile/open start: " + asset + " cache=" + cacheName);
            // NPU tuning: FAST_SINGLE_ANSWER maps to the compiler's TurboBoost preference
            // (performance_mode 3). LOW_LATENCY is optimization_hint 1. Keep the perf lock
            // on for the whole run (30 s) so turbo does not drop between model calls.
            NeuronDelegate.Options o = new NeuronDelegate.Options()
                    .setExecutionPreference(NeuronDelegate.Options.EXECUTION_PREFERENCE_FAST_SINGLE_ANSWER)
                    .setAllowFp16(true)
                    .setExecutionPriority(NeuronDelegate.Options.EXECUTION_PRIORITY_HIGH)
                    .setOptimizationHint(NeuronDelegate.Options.OPTIMIZATION_LOW_LATENCY)
                    .setBoostDuration(30000)
                    .setAcceleratorName("mtk-mdla")
                    .setCompileOptions(compileOptions)
                    .setCacheDir(cache.getAbsolutePath());
            m.del = new NeuronDelegate(o);
            try {
                m.it = new Interpreter(mapAsset(m.afd, m.ch), new Interpreter.Options().addDelegate(m.del).setNumThreads(4));
                m.backend = "NPU";
                npuOk = true;
            } catch (Throwable t) {
                Log.e(TAG, "NPU interpreter failed for " + asset + ", using CPU", t);
                try { m.del.close(); } catch (Throwable ig) {}
                m.del = null;
            }
        } catch (Throwable t) {
            if (useNpu) Log.e(TAG, "NPU delegate failed for " + asset + ", using CPU", t);
            m.del = null;
        }
        if (!npuOk) {
            try {
                m.it = new Interpreter(mapAsset(m.afd, m.ch), new Interpreter.Options().setNumThreads(4));
                m.backend = "CPU";
            } catch (Throwable t) {
                throw new IOException("Model load failed: " + asset, t);
            }
        }
        m.openMs = System.currentTimeMillis() - t0;
        Log.i(TAG, "Model loaded: " + asset + " backend=" + m.backend + " openMs=" + m.openMs);
        return m;
    }

    private void closeModel(Model m) {
        if (m == null) return;
        try { if (m.it != null) m.it.close(); } catch (Throwable ig) {}
        try { if (m.del != null) m.del.close(); } catch (Throwable ig) {}
        try { if (m.ch != null) m.ch.close(); } catch (Throwable ig) {}
        try { if (m.afd != null) m.afd.close(); } catch (Throwable ig) {}
    }

    /** Reloads an image model on CPU after an NPU runtime failure and remembers the fallback. */
    private Model reloadOnCpu(Model old) throws IOException {
        String asset = old.asset;
        Log.w(TAG, "Falling back to CPU for " + asset);
        closeModel(old);
        try (FileOutputStream fo = new FileOutputStream(new File(getFilesDir(), IMAGE_CPU_FALLBACK_MARKER))) {
            fo.write("CPU".getBytes("UTF-8"));
        } catch (Throwable ig) {}
        Model cpu = loadModel(asset, null, null, false);
        Log.i(TAG, "CPU fallback model ready: " + asset + " openMs=" + cpu.openMs);
        return cpu;
    }

    private void recomputeDenBackend() {
        if (denModels == null) return;
        int npuCount = 0;
        for (int i = 0; i < 4; i++) if (denModels[i] != null && "NPU".equals(denModels[i].backend)) npuCount++;
        denBackend = npuCount == 4 ? "NPU" : (npuCount == 0 ? "CPU" : "MIXED");
    }

    private void runDen(int idx, Object[] inputs, Object output) throws IOException {
        Model m = denModels[idx];
        try {
            runModel(m, inputs, output);
        } catch (Throwable t) {
            if (!"NPU".equals(m.backend)) throw t;
            Log.e(TAG, "NPU inference failed for " + m.asset + ", using CPU fallback", t);
            Model cpu = reloadOnCpu(m);
            denModels[idx] = cpu;
            recomputeDenBackend();
            runModel(cpu, inputs, output);
        }
    }

    private void runVae(Object[] inputs, Object output) throws IOException {
        try {
            runModel(vaeModel, inputs, output);
        } catch (Throwable t) {
            if (!"NPU".equals(vaeModel.backend)) throw t;
            Log.e(TAG, "NPU inference failed for " + vaeModel.asset + ", using CPU fallback", t);
            vaeModel = reloadOnCpu(vaeModel);
            runModel(vaeModel, inputs, output);
        }
    }

    private void loadAll() {
        try {
            final float totalW = 104.0f;
            float done = 0;
            progressLoad(0.5f / totalW, "Loading model data", "Reading token tables");
            tokenizer = new Tokenizer(getAssets().open("vocab.txt"), getAssets().open("merges.txt"));
            tokEmb = readFloats("tok_emb.bin");
            float[] nf = readFloats("null_prompt.bin");
            nullFeat = new float[T * D];
            System.arraycopy(nf, 0, nullFeat, 0, T * D);
            float[] bn = readFloats("vae_bn.bin");
            bnMean = new float[LAT];
            bnVar = new float[LAT];
            System.arraycopy(bn, 0, bnMean, 0, LAT);
            System.arraycopy(bn, LAT, bnVar, 0, LAT);
            chatTok = new ChatTokenizer(getAssets().open("chat_vocab.txt"), getAssets().open("chat_merges.txt"));
            done += 1.0f;

            // Start chat engine init now (first launch copies big assets and pages weights) so it
            // overlaps with the image/NPU model setup below.
            final ChatEngine[] chatInit = new ChatEngine[1];
            final Throwable[] chatInitErr = new Throwable[1];
            final ChatTokenizer chatTokRef = chatTok;
            Thread chatLoader = new Thread(() -> {
                try {
                    chatInit[0] = new ChatEngine(null, null, getAssets(), chatTokRef, getFilesDir());
                } catch (Throwable t) {
                    chatInitErr[0] = t;
                }
            }, "aurora-chatload");
            chatLoader.setDaemon(true);
            chatLoader.start();

            progressLoad(done / totalW, "Loading image text encoder", "");
            textModel = loadModel("text_encoder.tflite", "text", "--relax-fp32", false);
            done += 1.0f;

            progressLoad(done / totalW, "Building image generator", "Preparing (first time only)");
            prepModel = loadModel("prep.tflite", "prep", "--relax-fp32", false);
            prepCondFirst = prepModel.it.getOutputTensor(0).shape().length == 2;
            done += 1.0f;
            boolean imageNpu = !new File(getFilesDir(), IMAGE_CPU_FALLBACK_MARKER).exists();
            if (!imageNpu) Log.i(TAG, "Image CPU fallback enabled from previous run");
            denModels = new Model[4];
            for (int i = 0; i < 4; i++) {
                progressLoad(done / totalW, "Building image generator",
                        imageNpu ? "Part " + (i + 1) + " of 4 (first time only, about 90 s)" : "CPU fallback · part " + (i + 1) + " of 4");
                denModels[i] = loadModel("den_s" + i + ".tflite", "sec" + i + "a", "--relax-fp32", imageNpu);
                done += 22.0f;
            }
            recomputeDenBackend();

            progressLoad(done / totalW, "Building image decoder", imageNpu ? "First time only, about 25 s" : "CPU fallback");
            vaeModel = loadModel("vae_decoder.tflite", "vae2", "--relax-fp32 --npustt-exclude=SIN", imageNpu);
            done += 6.0f;

            chatLayerModels = null;
            chatLmModel = null;
            progressLoad(done / totalW, "Loading chat data", "Initializing native chat engine");
            try { chatLoader.join(); } catch (InterruptedException ig) {}
            if (chatInitErr[0] != null) Log.e(TAG, "Native chat unavailable, loading TFLite fallback", chatInitErr[0]);
            else if (chatInit[0] == null || !chatInit[0].useNative) Log.e(TAG, "Native chat unavailable (useNative=false), loading TFLite fallback");
            chat = chatInit[0];
            boolean nativeChat = chat != null && chat.useNative;
            if (nativeChat) {
                chatBackend = "NATIVE";
                done += 1.9f;
            } else {
                chat = null;
                chatLayerModels = new Model[CHAT_LAYERS];
                int chatNpu = 0;
                for (int l = 0; l < CHAT_LAYERS; l++) {
                    progressLoad(done / totalW, "Building chat model", "Layer " + (l + 1) + " of " + CHAT_LAYERS);
                    chatLayerModels[l] = loadModel("chat_l" + l + ".tflite", "chatL" + l, "--relax-fp32", true);
                    if (chatLayerModels[l].backend.equals("NPU")) chatNpu++;
                    done += 0.4f;
                }
                progressLoad(done / totalW, "Building chat model", "Output head");
                chatLmModel = loadModel("chat_lm.tflite", "chatLM", "--relax-fp32", true);
                if (chatLmModel.backend.equals("NPU")) chatNpu++;
                done += 0.3f;
                chatBackend = chatNpu == CHAT_LAYERS + 1 ? "NPU" : (chatNpu == 0 ? "CPU" : "MIXED");

                progressLoad(done / totalW, "Loading chat data", "Expert weights");
                Interpreter[] its = new Interpreter[CHAT_LAYERS];
                for (int l = 0; l < CHAT_LAYERS; l++) its[l] = chatLayerModels[l].it;
                chat = new ChatEngine(its, chatLmModel.it, getAssets(), chatTok, getFilesDir());
                done += 0.3f;
            }

            progressLoad(done / totalW, "Warming up models", "Chat engine and image pipeline");
            if (chat != null && chat.useNative) {
                chat.applyTuning(4, 4, 4);
                Log.i(TAG, "THREADS applied prefillThreads=4 decodeThreads=4 longPrefillThreads=4");
            }
            initImageBuffers();
            // Warm the image pipeline and the chat engine at the same time.
            final long[] wImg = {0};
            Thread imgWarm = new Thread(() -> {
                long tw = System.currentTimeMillis();
                try { warmupImageModels(); } catch (Throwable t) { Log.e(TAG, "IMAGE WARMUP FAILED", t); }
                wImg[0] = System.currentTimeMillis() - tw;
            }, "aurora-warmimg");
            imgWarm.start();
            long wChatMs = 0;
            if (chat != null) {
                long tw = System.currentTimeMillis();
                try { chat.warmup(); } catch (Throwable t) { Log.e(TAG, "CHAT WARMUP FAILED", t); }
                wChatMs = System.currentTimeMillis() - tw;
            }
            try { imgWarm.join(); } catch (InterruptedException ig) {}
            long wImgMs = wImg[0];
            Log.i(TAG, "WARMUP chatMs=" + wChatMs + " imageMs=" + wImgMs);
            done += 2.0f;

            ready.set(true);
            String info = "Image: " + denBackend + " | Chat: " + chatBackend;
            Log.i(TAG, "READY " + info);
            try (FileOutputStream fo = new FileOutputStream(new File(getFilesDir(), MARKER))) {
                fo.write(info.getBytes("UTF-8"));
            }
            ui.post(() -> {
                web.evaluateJavascript("window.onReady(" + JSONObject.quote(info) + ")", null);
                Toast.makeText(this, "Ready", Toast.LENGTH_SHORT).show();
            });
        } catch (Throwable t) {
            Log.e(TAG, "INIT FAILED", t);
            synchronized (loadLock) { loading = false; }
            try { if (chat != null && chatLayerModels != null) { /* leave models closed below */ } } catch (Throwable ig) {}
            final String msg = "Model load failed: " + t;
            ui.post(() -> {
                web.evaluateJavascript("window.onError(" + JSONObject.quote(msg) + ")", null);
            });
        }
    }

    // ---------------- image pipeline ----------------
    /** Runs the text encoder; features are written into the first half of text2Buf and mask2Buf. */
    private void runText(String prompt) throws IOException {
        int[] ids = tokenizer.encodeForModel(prompt);
        if (textXBuf == null) initImageBuffers();
        FloatBuffer xf = textXBuf.asFloatBuffer();
        FloatBuffer tm = textMaskBuf.asFloatBuffer();
        FloatBuffer m2 = mask2Buf.asFloatBuffer();
        xf.clear();
        tm.clear();
        for (int t = 0; t < T; t++) {
            xf.put(tokEmb, ids[t] * D, D);
            float mv = ids[t] != 0 ? 1f : 0f;
            tm.put(t, mv);
            m2.put(t, mv);
        }
        runModel(textModel, imgTextIn, textOutBuf);
    }

    /** Warms the image pipeline by running one real (1-step) generation with a dummy prompt. */
    private void warmupImageModels() {
        try {
            runPipeline("warmup", 1, 0);
        } catch (Throwable t) {
            Log.e(TAG, "Image warmup failed", t);
        }
    }

    private void runPipeline(String prompt, int steps, int seed) {
        long tStart = System.currentTimeMillis();
        StringBuilder timings = new StringBuilder();
        try {
            if (zLat == null) initImageBuffers();
            progress("Reading prompt", 0.08f, "Text encoder on " + textModel.backend);
            long t0 = System.currentTimeMillis();
            runText(prompt);
            long textMs = System.currentTimeMillis() - t0;
            timings.append("text ").append(textMs).append(" ms");
            Log.i(TAG, "text ms=" + textMs);

            Random rnd = new Random(seed);
            float[] z = zLat;
            for (int i = 0; i < z.length; i++) z[i] = (float) rnd.nextGaussian();
            int latN = LAT * HW * HW;
            FloatBuffer zinF = zinBuf.asFloatBuffer();
            FloatBuffer vF = vBuf.asFloatBuffer();

            final double shift = 1.5, guidance = 4.0, offBelow = 0.05;
            // The timestep/text conditioning (prep) does not depend on z, so compute it for all steps
            // on a background CPU thread while the NPU runs the denoiser sections.
            final int stepsN = steps;
            final ByteBuffer workerText = text2Buf.duplicate().order(ByteOrder.nativeOrder());
            final ByteBuffer workerMask = mask2Buf.duplicate().order(ByteOrder.nativeOrder());
            final float[][] pMods = new float[stepsN][];
            final float[][] pConds = new float[stepsN][];
            final Object prepLock = new Object();
            final int[] prepReady = {0};
            final Throwable[] prepErr = {null};
            final boolean condFirst = prepCondFirst;
            Thread prepThread = new Thread(() -> {
                ByteBuffer wSin = directFloats(2 * 256);
                ByteBuffer wCond = directFloats(2 * D);
                ByteBuffer wMod = directFloats(2 * 6 * D);
                FloatBuffer wSinF = wSin.asFloatBuffer();
                FloatBuffer wCondF = wCond.asFloatBuffer();
                FloatBuffer wModF = wMod.asFloatBuffer();
                Object[] ins = new Object[]{wSin, workerText, workerMask};
                java.util.Map<Integer, Object> outsM = new java.util.HashMap<>();
                outsM.put(0, condFirst ? wCond : wMod);
                outsM.put(1, condFirst ? wMod : wCond);
                try {
                    for (int i = 0; i < stepsN; i++) {
                        double u0 = 1.0 - (double) i / stepsN;
                        double tc = shift * u0 / (1 + (shift - 1) * u0);
                        double aScale = 1000.0 * tc;
                        for (int j = 0; j < 128; j++) {
                            double a = aScale * SINUS_F[j];
                            float cval = (float) Math.cos(a), sval = (float) Math.sin(a);
                            wSinF.put(j, cval); wSinF.put(128 + j, sval);
                            wSinF.put(256 + j, cval); wSinF.put(256 + 128 + j, sval);
                        }
                        runDirect(prepModel.it, ins, outsM);
                        float[] cm = new float[2 * D];
                        float[] mm = new float[2 * 6 * D];
                        wCondF.clear(); wCondF.get(cm);
                        wModF.clear(); wModF.get(mm);
                        synchronized (prepLock) {
                            pConds[i] = cm; pMods[i] = mm;
                            prepReady[0] = i + 1;
                            prepLock.notifyAll();
                        }
                    }
                } catch (Throwable t) {
                    synchronized (prepLock) { prepErr[0] = t; prepLock.notifyAll(); }
                }
            }, "aurora-prep");
            prepThread.setDaemon(true);
            prepThread.start();

            long totalDenMs = 0;
            for (int i = 0; i < steps; i++) {
                double u0 = 1.0 - (double) i / steps, u1 = 1.0 - (double) (i + 1) / steps;
                double tc = shift * u0 / (1 + (shift - 1) * u0);
                double tn = shift * u1 / (1 + (shift - 1) * u1);
                zinF.clear();
                zinF.put(z);
                zinF.put(z);
                synchronized (prepLock) {
                    while (prepReady[0] <= i && prepErr[0] == null) prepLock.wait();
                    if (prepErr[0] != null) throw new RuntimeException("prep failed", prepErr[0]);
                }
                modBuf.asFloatBuffer().put(pMods[i]);
                condBuf.asFloatBuffer().put(pConds[i]);
                long s1 = System.currentTimeMillis();
                runDen(0, imgDen0In, hs0Buf);
                runDen(1, imgDen1In, hs1Buf);
                runDen(2, imgDen2In, hmidBuf);
                runDen(3, imgDen3In, vBuf);
                long s5 = System.currentTimeMillis();
                totalDenMs += s5 - s1;
                float dt = (float) (tn - tc);
                if (tc > offBelow) {
                    for (int k = 0; k < latN; k++) {
                        float vc = vF.get(k);            // batch 0 = conditional
                        float vu = vF.get(latN + k);     // batch 1 = unconditional
                        z[k] += dt * (vu + (float) guidance * (vc - vu));
                    }
                } else {
                    for (int k = 0; k < latN; k++) z[k] += dt * vF.get(k);
                }
                final int stepNo = i + 1;
                progress("Generating step " + stepNo + "/" + steps, 0.12f + 0.76f * stepNo / steps, "");
            }
            try { prepThread.join(1000); } catch (InterruptedException ig) {}
            timings.append(" | denoise ").append(totalDenMs).append(" ms (").append(totalDenMs / steps).append(" ms/step)");
            Log.i(TAG, "denoise ms=" + totalDenMs + " perStep=" + (totalDenMs / steps));

            progress("Decoding image", 0.90f, "");
            FloatBuffer packedF = packedBuf.asFloatBuffer();
            for (int c = 0; c < 32; c++) {
                float mean = bnMean[c];
                float sq = (float) Math.sqrt(bnVar[c] + 1e-4);
                for (int a = 0; a < 2; a++)
                    for (int bb = 0; bb < 2; bb++)
                        for (int h = 0; h < 16; h++)
                            for (int w = 0; w < 16; w++) {
                                int ch = c * 4 + a * 2 + bb;
                                float val = z[ch * 256 + h * 16 + w] * sq + mean;
                                int idx = ((h * 2 + a) * 32 + (w * 2 + bb)) * 32 + c;
                                packedF.put(idx, val);
                            }
            }
            long d0 = System.currentTimeMillis();
            runVae(imgVaeIn, imgOutBuf);
            long decMs = System.currentTimeMillis() - d0;
            timings.append(" | decode ").append(decMs).append(" ms");
            Log.i(TAG, "decode ms=" + decMs);
            FloatBuffer imgF = imgOutBuf.asFloatBuffer();

            Bitmap bmp = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888);
            int[] px = imgPx;
            for (int i = 0; i < 256 * 256; i++) {
                int r = toByte(imgF.get(i * 3)), g = toByte(imgF.get(i * 3 + 1)), bl = toByte(imgF.get(i * 3 + 2));
                px[i] = 0xFF000000 | (r << 16) | (g << 8) | bl;
            }
            bmp.setPixels(px, 0, 256, 0, 0, 256, 256);
            lastBitmap = bmp;
            lastSeed = seed;

            long totalMs = System.currentTimeMillis() - tStart;
            String info = String.format(Locale.US, "Total %.1f s | Seed %d | Text %d ms | Denoise %d ms/step | Decode %d ms",
                    totalMs / 1000.0, seed, textMs, totalDenMs / steps, decMs);
            Log.i(TAG, "DONE totalMs=" + totalMs + " " + timings);
            progress("Done", 1.0f, info);
            if (!batchActive) {
                ByteArrayOutputStream png = new ByteArrayOutputStream();
                bmp.compress(Bitmap.CompressFormat.PNG, 100, png);
                String dataUrl = "data:image/png;base64," + Base64.encodeToString(png.toByteArray(), Base64.NO_WRAP);
                ui.post(() -> web.evaluateJavascript("window.onDone(" + JSONObject.quote(dataUrl) + "," + (totalMs / 1000.0) + "," + JSONObject.quote(info) + ")", null));
            }
        } catch (Throwable t) {
            Log.e(TAG, "GENERATE FAILED", t);
            if (batchActive) {
                batchPipelineError = t;
            } else {
                final String msg = String.valueOf(t);
                ui.post(() -> web.evaluateJavascript("window.onError(" + JSONObject.quote(msg) + ")", null));
            }
        } finally {
            if (!batchActive) busy.set(false);
        }
    }

    private static void rewind(Object o) {
        if (o instanceof ByteBuffer) ((ByteBuffer) o).position(0);
    }

    /** Runs a model with direct ByteBuffers; TFLite advances buffer positions on copy, so rewind around every call. */
    private static void runDirect(Interpreter it, Object[] inputs, java.util.Map<Integer, Object> outs) {
        for (Object in : inputs) rewind(in);
        for (Object out : outs.values()) rewind(out);
        it.runForMultipleInputsOutputs(inputs, outs);
        for (Object out : outs.values()) rewind(out);
    }

    private void runModel(Model m, Object[] inputs, Object output) {
        modelOuts.put(0, output);
        runDirect(m.it, inputs, modelOuts);
    }

    private static int toByte(float v) {
        if (v < -1f) v = -1f;
        if (v > 1f) v = 1f;
        int q = Math.round((v + 1f) * 127.5f);
        return q < 0 ? 0 : (q > 255 ? 255 : q);
    }

    private void progress(String phase, float frac, String detail) {
        if (batchActive) {
            int idx = batchIndex, total = Math.max(1, batchTotal);
            float f = (idx + Math.max(0f, Math.min(1f, frac))) / total;
            String label = "Image " + (idx + 1) + "/" + total + " · " + phase;
            final String js = "window.onBatchProgress(" + JSONObject.quote(label) + "," + f + "," + JSONObject.quote(detail) + ")";
            ui.post(() -> web.evaluateJavascript(js, null));
            return;
        }
        final String js = "window.onProgress(" + JSONObject.quote(phase) + "," + frac + "," + JSONObject.quote(detail) + ")";
        ui.post(() -> web.evaluateJavascript(js, null));
    }

    private boolean saveToGallery() {
        Bitmap bmp = lastBitmap;
        if (bmp == null) return false;
        try {
            ContentValues cv = new ContentValues();
            cv.put(MediaStore.Images.Media.DISPLAY_NAME, "aurora_" + lastSeed + "_" + System.currentTimeMillis() + ".png");
            cv.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
            cv.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/AuroraIMG");
            Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
            if (uri == null) return false;
            try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                if (os == null) return false;
                bmp.compress(Bitmap.CompressFormat.PNG, 100, os);
            }
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "SAVE FAILED", t);
            return false;
        }
    }

    /** Saves a bitmap into Pictures/AuroraIMG/<folder>/ through MediaStore (no storage permission needed). */
    private String saveToBatchFolder(Bitmap bmp, String folder, String fileName) {
        if (bmp == null) return null;
        try {
            ContentValues cv = new ContentValues();
            cv.put(MediaStore.Images.Media.DISPLAY_NAME, fileName);
            cv.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
            cv.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/AuroraIMG/" + folder);
            Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
            if (uri == null) return null;
            try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                if (os == null) return null;
                bmp.compress(Bitmap.CompressFormat.PNG, 100, os);
            }
            return uri.toString();
        } catch (Throwable t) {
            Log.e(TAG, "BATCH SAVE FAILED", t);
            return null;
        }
    }

    private List<String> readPrompts(Uri uri) throws IOException {
        InputStream is = getContentResolver().openInputStream(uri);
        if (is == null) throw new IOException("Cannot open file");
        ByteArrayOutputStream bo = new ByteArrayOutputStream();
        try {
            byte[] buf = new byte[8192];
            int n, total = 0;
            while ((n = is.read(buf)) > 0) {
                total += n;
                if (total > 2 * 1024 * 1024) throw new IOException("Prompt file is too large");
                bo.write(buf, 0, n);
            }
        } finally {
            try { is.close(); } catch (Throwable ig) {}
        }
        String text = bo.toString("UTF-8");
        if (text.startsWith("\uFEFF")) text = text.substring(1);
        List<String> out = new ArrayList<>();
        for (String line : text.split("\\r?\\n")) {
            String s = line.trim();
            if (!s.isEmpty()) out.add(s);
        }
        return out;
    }

    private String displayName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                String s = c.getString(0);
                if (s != null && !s.isEmpty()) return s;
            }
        } catch (Throwable ig) {}
        String s = uri.getLastPathSegment();
        return s == null ? "prompts.txt" : s;
    }

    private static String slug(String prompt) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < prompt.length() && sb.length() < 28; i++) {
            char c = Character.toLowerCase(prompt.charAt(i));
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) sb.append(c);
            else if (sb.length() > 0 && sb.charAt(sb.length() - 1) != '_') sb.append('_');
        }
        while (sb.length() > 0 && sb.charAt(sb.length() - 1) == '_') sb.setLength(sb.length() - 1);
        return sb.length() == 0 ? "image" : sb.toString();
    }

    // ---------------- JS bridge ----------------
    private final class Bridge {
        @JavascriptInterface
        public boolean needsSetup() {
            return !new File(getFilesDir(), MARKER).exists();
        }

        @JavascriptInterface
        public void startSetup() {
            startLoad();
        }

        @JavascriptInterface
        public boolean isReady() {
            return ready.get();
        }

        @JavascriptInterface
        public void chat(final String historyJson) {
            chatWith(historyJson, null);
        }

        /** historyJson: [{role, content}], settingsJson: {temperature, topK, topP, repeatPenalty, maxTokens, systemPrompt}. */
        @JavascriptInterface
        public void chatWith(final String historyJson, final String settingsJson) {
            if (!ready.get() || chat == null) {
                ui.post(() -> web.evaluateJavascript("window.onChatError('Models are still loading. Please wait.')", null));
                return;
            }
            if (!busy.compareAndSet(false, true)) {
                ui.post(() -> web.evaluateJavascript("window.onChatError('The model is busy. Please wait.')", null));
                return;
            }
            float temp = 0.3f, topP = 0.98f, repeatPenalty = 1.15f;
            int topK = 20, maxNew = 0;
            String systemPrompt = "";
            JSONObject s = null;
            try { if (settingsJson != null) s = new JSONObject(settingsJson); } catch (Throwable t) { s = null; }
            if (s != null) {
                temp = (float) s.optDouble("temperature", temp);
                topK = s.optInt("topK", topK);
                topP = (float) s.optDouble("topP", topP);
                repeatPenalty = (float) s.optDouble("repeatPenalty", repeatPenalty);
                maxNew = s.optInt("maxTokens", maxNew);
                systemPrompt = s.optString("systemPrompt", "");
            }
            if (!(temp >= 0f) || temp > 2f) temp = 0.3f;
            if (topK < 1) topK = 1; else if (topK > 200) topK = 200;
            if (!(topP > 0f) || topP > 1f) topP = 0.98f;
            if (!(repeatPenalty >= 1f)) repeatPenalty = 1.15f; else if (repeatPenalty > 2f) repeatPenalty = 2f;
            if (maxNew < 0) maxNew = 0; else if (maxNew > ChatEngine.MAXP - 1) maxNew = ChatEngine.MAXP - 1;
            final float fTemp = temp, fTopP = topP, fRep = repeatPenalty;
            final int fTopK = topK, fMaxNew = maxNew;
            final List<String[]> msgs = new ArrayList<>();
            try {
                if (systemPrompt != null && !systemPrompt.trim().isEmpty()) {
                    msgs.add(new String[]{"system", systemPrompt.trim()});
                }
                JSONArray arr = new JSONArray(historyJson);
                for (int i = 0; i < arr.length(); i++) {
                    JSONObject o = arr.getJSONObject(i);
                    msgs.add(new String[]{o.optString("role", "user"), o.optString("content", "")});
                }
            } catch (Throwable t) {
                busy.set(false);
                final String msg = "Bad chat input: " + t;
                ui.post(() -> web.evaluateJavascript("window.onChatError(" + JSONObject.quote(msg) + ")", null));
                return;
            }
            // Stream text with no artificial pacing: the first delta flushes to the WebView
            // immediately, later deltas are coalesced on a 16 ms cadence so it is not flooded at 1000+ tok/s.
            final StringBuilder pending = new StringBuilder();
            final AtomicBoolean scheduled = new AtomicBoolean(false);
            final AtomicBoolean finished = new AtomicBoolean(false);
            final AtomicBoolean firstDelta = new AtomicBoolean(true);
            final AtomicInteger ctxUsed = new AtomicInteger(-1);
            final AtomicInteger ctxLimit = new AtomicInteger(ChatEngine.MAXP - 1);
            final Runnable flush = new Runnable() {
                @Override public void run() {
                    scheduled.set(false);
                    if (finished.get()) return;
                    String d;
                    synchronized (pending) { d = pending.toString(); pending.setLength(0); }
                    int cu = ctxUsed.getAndSet(-1);
                    int cl = ctxLimit.get();
                    if (d.isEmpty() && cu < 0) return;
                    StringBuilder js = new StringBuilder();
                    if (cu >= 0) js.append("window.onChatContext(").append(cu).append(',').append(cl).append(");");
                    if (!d.isEmpty()) js.append("window.onChatDelta(").append(JSONObject.quote(d)).append(");");
                    web.evaluateJavascript(js.toString(), null);
                }
            };
            new Thread(() -> {
                try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_AUDIO); } catch (Throwable ig) {}
                chat.generate(msgs, fMaxNew, fTemp, fTopK, fTopP, fRep, new ChatEngine.Listener() {
                public void onDelta(String delta) {
                    synchronized (pending) { pending.append(delta); }
                    if (finished.get()) return;
                    if (scheduled.compareAndSet(false, true)) {
                        if (firstDelta.compareAndSet(true, false)) ui.post(flush);
                        else ui.post(flush);
                    }
                }
                public void onContext(int used, int limit) {
                    // Piggyback on the next delta/done flush instead of scheduling an extra WebView call.
                    ctxUsed.set(used);
                    ctxLimit.set(limit);
                }
                public void onDone(String stats, boolean stopped) {
                    onDoneInfo(stats, stopped, false);
                }
                public void onDoneInfo(String stats, boolean stopped, boolean contextFull) {
                    busy.set(false);
                    finished.set(true);
                    ui.post(() -> {
                        String d;
                        synchronized (pending) { d = pending.toString(); pending.setLength(0); }
                        int cu = ctxUsed.getAndSet(-1);
                        int cl = ctxLimit.get();
                        StringBuilder js = new StringBuilder();
                        if (cu >= 0) js.append("window.onChatContext(").append(cu).append(',').append(cl).append(");");
                        if (!d.isEmpty()) js.append("window.onChatDelta(").append(JSONObject.quote(d)).append(");");
                        js.append("window.onChatDone(").append(JSONObject.quote(stats)).append(',')
                          .append(stopped).append(',').append(contextFull).append(");");
                        web.evaluateJavascript(js.toString(), null);
                    });
                }
                public void onError(String msg) {
                    busy.set(false);
                    finished.set(true);
                    ui.post(() -> {
                        String d;
                        synchronized (pending) { d = pending.toString(); pending.setLength(0); }
                        StringBuilder js = new StringBuilder();
                        if (!d.isEmpty()) js.append("window.onChatDelta(").append(JSONObject.quote(d)).append(");");
                        js.append("window.onChatError(").append(JSONObject.quote(msg)).append(");");
                        web.evaluateJavascript(js.toString(), null);
                    });
                }
            });
            }, "aurora-chat").start();
        }

        @JavascriptInterface
        public void stopChat() {
            if (chat != null) chat.stop();
        }

        @JavascriptInterface
        public void generate(final String prompt, final int steps, final String seedText) {
            if (!ready.get()) {
                ui.post(() -> web.evaluateJavascript("window.onError('Models are still loading. Please wait.')", null));
                return;
            }
            if (!busy.compareAndSet(false, true)) return;
            int stepsClamped = Math.max(1, Math.min(STEPS_MAX, steps));
            int seed;
            try {
                String s = seedText == null ? "" : seedText.trim();
                seed = s.isEmpty() ? (int) (System.nanoTime() & 0x7fffffff) : (int) Long.parseLong(s);
            } catch (Exception e) {
                seed = (int) (System.nanoTime() & 0x7fffffff);
            }
            final int finalSeed = seed;
            final int finalSteps = stepsClamped;
            new Thread(() -> runPipeline(prompt == null ? "" : prompt, finalSteps, finalSeed), "aurora-gen").start();
        }

        @JavascriptInterface
        public void saveImage() {
            if (lastBitmap == null) return;
            new Thread(() -> {
                final boolean ok = saveToGallery();
                ui.post(() -> {
                    Toast.makeText(MainActivity.this, ok ? "Saved to Pictures/AuroraIMG" : "Could not save image", Toast.LENGTH_SHORT).show();
                    web.evaluateJavascript("window.onSaved(" + ok + ")", null);
                });
            }).start();
        }

        /** Opens the system file picker for a prompts .txt and runs the batch. */
        @JavascriptInterface
        public void pickPrompts(int steps) {
            if (!ready.get()) {
                ui.post(() -> Toast.makeText(MainActivity.this, "Models are still loading. Please wait.", Toast.LENGTH_SHORT).show());
                return;
            }
            if (busy.get()) return;
            pendingBatchSteps = Math.max(1, Math.min(STEPS_MAX, steps));
            final Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("*/*");
            i.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"text/plain", "text/*"});
            ui.post(() -> {
                try {
                    startActivityForResult(i, REQ_PROMPT_FILE);
                } catch (Throwable t) {
                    Toast.makeText(MainActivity.this, "Could not open file picker: " + t, Toast.LENGTH_SHORT).show();
                }
            });
        }

        @JavascriptInterface
        public void stopBatch() {
            batchCancel = true;
        }
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_PROMPT_FILE) return;
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;
        if (!ready.get()) {
            Toast.makeText(this, "Models are still loading. Please wait.", Toast.LENGTH_SHORT).show();
            return;
        }
        if (!busy.compareAndSet(false, true)) return;
        final Uri uri = data.getData();
        final int steps = Math.max(1, Math.min(STEPS_MAX, pendingBatchSteps));
        new Thread(() -> {
            List<String> prompts;
            String fileName;
            try {
                fileName = displayName(uri);
                prompts = readPrompts(uri);
            } catch (Throwable t) {
                busy.set(false);
                Log.e(TAG, "BATCH READ FAILED", t);
                ui.post(() -> Toast.makeText(MainActivity.this, "Could not read file: " + t.getMessage(), Toast.LENGTH_SHORT).show());
                return;
            }
            if (prompts.isEmpty()) {
                busy.set(false);
                ui.post(() -> Toast.makeText(MainActivity.this, "No prompts found in the file.", Toast.LENGTH_SHORT).show());
                return;
            }
            final int total = prompts.size();
            final String folder = "Batch_" + new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            final String label = fileName;
            batchCancel = false;
            batchPipelineError = null;
            batchTotal = total;
            batchIndex = 0;
            batchActive = true;
            Log.i(TAG, "BATCH START total=" + total + " steps=" + steps + " folder=" + folder + " file=" + fileName);
            ui.post(() -> web.evaluateJavascript("window.onBatchStart(" + total + "," + JSONObject.quote(label) + "," + JSONObject.quote(folder) + ")", null));
            int saved = 0;
            boolean stopped = false;
            String error = null;
            try {
                for (int i = 0; i < total; i++) {
                    if (batchCancel) { stopped = true; break; }
                    batchIndex = i;
                    batchPipelineError = null;
                    int seed = (int) ((System.nanoTime() + (long) i * 2654435761L) & 0x7fffffff);
                    Log.i(TAG, "BATCH IMAGE " + (i + 1) + "/" + total + " seed=" + seed + " prompt=" + prompts.get(i));
                    runPipeline(prompts.get(i), steps, seed);
                    if (batchPipelineError != null) {
                        error = String.valueOf(batchPipelineError);
                        break;
                    }
                    Bitmap bmp = lastBitmap;
                    if (bmp == null) { error = "No image produced"; break; }
                    ByteArrayOutputStream png = new ByteArrayOutputStream();
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, png);
                    final String previewUrl = "data:image/png;base64," + Base64.encodeToString(png.toByteArray(), Base64.NO_WRAP);
                    final int previewNo = i + 1;
                    ui.post(() -> web.evaluateJavascript("window.onBatchImage(" + JSONObject.quote(previewUrl) + "," + previewNo + "," + total + ")", null));
                    String name = String.format(Locale.US, "%03d_%s.png", i + 1, slug(prompts.get(i)));
                    if (saveToBatchFolder(bmp, folder, name) == null) {
                        error = "Could not save image " + (i + 1);
                        break;
                    }
                    saved++;
                    final int sn = saved;
                    ui.post(() -> web.evaluateJavascript("window.onBatchSaved(" + sn + ")", null));
                }
            } catch (Throwable t) {
                Log.e(TAG, "BATCH FAILED", t);
                error = String.valueOf(t);
            } finally {
                batchActive = false;
                busy.set(false);
            }
            final int fSaved = saved;
            final boolean fStopped = stopped;
            final String fErr = error;
            final String path = "Pictures/AuroraIMG/" + folder;
            Log.i(TAG, "BATCH DONE saved=" + fSaved + "/" + total + " folder=" + path + " stopped=" + fStopped + " error=" + fErr);
            ui.post(() -> web.evaluateJavascript("window.onBatchDone(" + fSaved + "," + total + "," + JSONObject.quote(path) + "," + fStopped + "," + JSONObject.quote(fErr == null ? "" : fErr) + ")", null));
        }, "aurora-batch").start();
    }

    @Override protected void onDestroy() {
        super.onDestroy();
        closeModel(textModel);
        closeModel(prepModel);
        if (denModels != null) for (Model m : denModels) closeModel(m);
        closeModel(vaeModel);
        if (chatLayerModels != null) for (Model m : chatLayerModels) closeModel(m);
        closeModel(chatLmModel);
    }
}
