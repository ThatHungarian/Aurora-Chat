#include <jni.h>
#include <string>
#include <vector>
#include <android/log.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <sys/stat.h>
#include <cstdio>
#include <cmath>
#include <thread>
#include <cstdint>
#include <ctime>
#include <cstring>
#include <cerrno>
#include "aurora_engine.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "AuroraNative", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "AuroraNative", __VA_ARGS__)

static aurora::Engine* g_eng = nullptr;
static jfieldID g_cancelField = nullptr;

static bool fileSizeMatches(const char* p, off_t expected) {
    struct stat st;
    return stat(p, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == expected;
}

// Extract an asset to targetDir/name if not already there with the right size. Returns full path.
// Uses a large buffer for speed, writes to a .part file and renames at the end, so an
// interrupted copy never leaves a partial file that looks valid.
static std::string extractAsset(AAssetManager* mgr, const char* name, const char* targetDir) {
    std::string outPath = std::string(targetDir) + "/" + name;
    AAsset* a = AAssetManager_open(mgr, name, AASSET_MODE_STREAMING);
    if (!a) { LOGE("cannot open asset %s", name); return ""; }
    off_t expected = AAsset_getLength(a);
    if (fileSizeMatches(outPath.c_str(), expected)) {
        AAsset_close(a);
        LOGI("asset already extracted: %s", outPath.c_str());
        return outPath;
    }
    std::string tmpPath = outPath + ".part";
    FILE* f = fopen(tmpPath.c_str(), "wb");
    if (!f) { LOGE("cannot create %s: %s", tmpPath.c_str(), strerror(errno)); AAsset_close(a); return ""; }
    std::vector<char> buf(1 << 20);
    int n;
    long total = 0;
    bool writeOk = true;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while ((n = AAsset_read(a, buf.data(), (int)buf.size())) > 0) {
        if (fwrite(buf.data(), 1, (size_t)n, f) != (size_t)n) { writeOk = false; break; }
        total += n;
    }
    fclose(f);
    AAsset_close(a);
    if (!writeOk || total != (long)expected) {
        LOGE("extract %s failed: got %ld of %lld bytes", name, total, (long long)expected);
        remove(tmpPath.c_str());
        return "";
    }
    if (rename(tmpPath.c_str(), outPath.c_str()) != 0) {
        LOGE("rename %s failed: %s", tmpPath.c_str(), strerror(errno));
        remove(tmpPath.c_str());
        return "";
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    long ms = (t1.tv_sec - t0.tv_sec) * 1000L + (t1.tv_nsec - t0.tv_nsec) / 1000000L;
    LOGI("extracted %s (%ld bytes) in %ld ms -> %s", name, total, ms, outPath.c_str());
    return outPath;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_freebuff_aurora_ChatEngine_nativeInit(JNIEnv* env, jclass cls, jobject assetManagerObj, jstring targetDirStr) {
    (void)cls;
    if (!g_cancelField) {
        jclass ce = env->FindClass("com/freebuff/aurora/ChatEngine");
        if (ce) {
            g_cancelField = env->GetFieldID(ce, "cancel", "Z");
            env->DeleteLocalRef(ce);
        }
    }
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManagerObj);
    const char* td = env->GetStringUTFChars(targetDirStr, 0);
    std::string dir(td);
    env->ReleaseStringUTFChars(targetDirStr, td);

    std::string densePath = extractAsset(mgr, "chat_dense.bin", dir.c_str());
    std::string expPath   = extractAsset(mgr, "chat_experts.bin", dir.c_str());
    std::string auxPath   = extractAsset(mgr, "chat_aux.bin", dir.c_str());
    if (densePath.empty() || expPath.empty() || auxPath.empty()) {
        LOGE("extraction failed");
        return JNI_FALSE;
    }
    if (g_eng) { delete g_eng; g_eng = nullptr; }
    g_eng = new aurora::Engine();
    bool ok = g_eng->load(densePath, expPath, auxPath);
    if (!ok) { LOGE("nativeInit failed: %s", g_eng->err.c_str()); }
    else { LOGI("nativeInit ok prefillThreads=%d decodeThreads=%d longPrefillThreads=%d", g_eng->prefillThreadCount(), g_eng->decodeThreadCount(), g_eng->longPrefillThreadCount()); }
    return ok ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_freebuff_aurora_ChatEngine_nativeReset(JNIEnv*, jclass) {
    if (g_eng) g_eng->reset();
}

extern "C" JNIEXPORT void JNICALL
Java_com_freebuff_aurora_ChatEngine_nativeStop(JNIEnv*, jclass) {
    if (g_eng) g_eng->setStopped(true);
}

struct CancelCtx {
    JNIEnv* env;
    jobject obj;
    jfieldID fid;
};

static bool jniCancelPoll(void* vp) {
    CancelCtx* c = (CancelCtx*)vp;
    if (!c->fid || !c->obj) return false;
    return c->env->GetBooleanField(c->obj, c->fid) != JNI_FALSE;
}

struct TokenCtx {
    JNIEnv* env;
    jobject sink;
    jmethodID mid;
};

static void jniTokenPoll(void* vp, int id) {
    TokenCtx* c = (TokenCtx*)vp;
    if (!c->sink || !c->mid) return;
    c->env->CallVoidMethod(c->sink, c->mid, (jint)id);
    if (c->env->ExceptionCheck()) c->env->ExceptionClear();
}

// Streams every generated token to sink.onToken(int) on the calling thread.
extern "C" JNIEXPORT jintArray JNICALL
Java_com_freebuff_aurora_ChatEngine_nativeGenerate(JNIEnv* env, jobject thiz, jintArray promptIds, jint maxNew, jfloat temp, jint topK, jfloat topP, jfloat repeatPenalty, jobject sink) {
    if (!g_eng) return nullptr;
    jsize n = env->GetArrayLength(promptIds);
    std::vector<int> ids(n);
    env->GetIntArrayRegion(promptIds, 0, n, ids.data());
    CancelCtx ctx{env, thiz, g_cancelField};
    g_eng->setStopCallback(&jniCancelPoll, &ctx);
    g_eng->setTopP((float)topP);
    g_eng->setRepeatPenalty((float)repeatPenalty);
    TokenCtx tctx{env, sink, nullptr};
    if (sink) {
        jclass sc = env->GetObjectClass(sink);
        if (sc) {
            tctx.mid = env->GetMethodID(sc, "onToken", "(I)V");
            env->DeleteLocalRef(sc);
        }
        if (env->ExceptionCheck()) { env->ExceptionClear(); tctx.mid = nullptr; }
        if (tctx.mid) g_eng->setTokenCallback(&jniTokenPoll, &tctx);
    }
    bool stopped = false;
    std::vector<int> out = g_eng->generate(ids, (int)maxNew, (float)temp, (int)topK, stopped);
    g_eng->setTokenCallback(nullptr, nullptr);
    g_eng->setStopCallback(nullptr, nullptr);
    jintArray res = env->NewIntArray((jsize)out.size());
    if (!out.empty() && res) env->SetIntArrayRegion(res, 0, (jsize)out.size(), out.data());
    return res;
}

// Runs a tiny prefill + decode to page in weights and warm the thread pool.
extern "C" JNIEXPORT jlong JNICALL
Java_com_freebuff_aurora_ChatEngine_nativeWarmup(JNIEnv*, jclass) {
    if (!g_eng) return 0;
    // Warm up with a representative prompt: 64 tokens (spans all layers and routed
    // experts) plus 8 decoded tokens to page in the LM head and decode path.
    std::vector<int> prompt = {0, 3744, 28, 415, 10032, 3, 694, 350, 340, 33, 201, 3894, 28};
    unsigned s = 5;
    while ((int)prompt.size() < 64) { s = s * 1664525u + 1013904223u; prompt.push_back(3 + (int)((s >> 8) % 16000)); }
    bool stopped = false;
    g_eng->setTokenCallback(nullptr, nullptr);
    g_eng->setStopCallback(nullptr, nullptr);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    // Use the default sampling settings (temp 0.7, topK 40) so the sampling path is warm too.
    g_eng->generate(prompt, 8, 0.7f, 40, stopped);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (jlong)((t1.tv_sec - t0.tv_sec) * 1000L + (t1.tv_nsec - t0.tv_nsec) / 1000000L);
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_freebuff_aurora_ChatEngine_nativeLastTimings(JNIEnv* env, jclass) {
    jlong v[4] = {0, 0, 0, 0};
    if (g_eng) {
        uint64_t p = 0, d = 0;
        int pt = 0, gt = 0;
        g_eng->lastTimings(p, d, pt, gt);
        v[0] = (jlong)p;
        v[1] = (jlong)d;
        v[2] = (jlong)pt;
        v[3] = (jlong)gt;
    }
    jlongArray a = env->NewLongArray(4);
    if (a) env->SetLongArrayRegion(a, 0, 4, v);
    return a;
}

extern "C" JNIEXPORT void JNICALL
Java_com_freebuff_aurora_ChatEngine_nativeSetConfig(JNIEnv*, jclass, jint prefillThreads, jint decodeThreads, jint longPrefillThreads) {
    if (!g_eng) return;
    if (prefillThreads > 0) g_eng->setPrefillThreads((int)prefillThreads);
    if (decodeThreads > 0) g_eng->setDecodeThreads((int)decodeThreads);
    if (longPrefillThreads > 0) g_eng->setLongPrefillThreads((int)longPrefillThreads);
    LOGI("nativeSetConfig prefillThreads=%d decodeThreads=%d longPrefillThreads=%d",
         g_eng->prefillThreadCount(), g_eng->decodeThreadCount(), g_eng->longPrefillThreadCount());
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_freebuff_aurora_ChatEngine_nativeGetConfig(JNIEnv* env, jclass) {
    jint v[3] = {1, 1, 4};
    if (g_eng) { v[0] = g_eng->prefillThreadCount(); v[1] = g_eng->decodeThreadCount(); v[2] = g_eng->longPrefillThreadCount(); }
    jintArray a = env->NewIntArray(3);
    if (a) env->SetIntArrayRegion(a, 0, 3, v);
    return a;
}
