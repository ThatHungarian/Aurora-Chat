package com.freebuff.aurora;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** ByteLevel BPE tokenizer for AuroraIMG2 (vocab 16384, GPT-2 style pre-tokenization). */
public final class Tokenizer {
    public static final int MAX_LEN = 192;
    public static final int BOS_ID = 2, EOS_ID = 3;

    private static final Pattern PRETOK = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
            0);
    private static final Pattern WS = Pattern.compile("\\s+", 0);

    private final String[] idToTok;
    private final Map<String, Integer> vocab;
    private final Map<String, Integer> ranks;
    private final char[] byteToChar = new char[256];
    private final Map<String, int[]> cache = new HashMap<>();

    public Tokenizer(InputStream vocabIn, InputStream mergesIn) throws IOException {
        List<String> toks = readLines(vocabIn);
        idToTok = new String[toks.size()];
        vocab = new HashMap<>(toks.size() * 2);
        for (int i = 0; i < toks.size(); i++) {
            idToTok[i] = toks.get(i);
            vocab.put(idToTok[i], i);
        }
        List<String> merges = readLines(mergesIn);
        ranks = new HashMap<>(merges.size() * 2);
        for (int i = 0; i < merges.size(); i++) {
            String m = merges.get(i);
            int sp = m.indexOf(' ');
            if (sp > 0) ranks.put(m.substring(0, sp) + "\u0000" + m.substring(sp + 1), i);
        }
        // GPT-2 bytes_to_unicode mapping
        List<Integer> bs = new ArrayList<>();
        for (int b = '!'; b <= '~'; b++) bs.add(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.add(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.add(b);
        List<Integer> cs = new ArrayList<>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (!bs.contains(b)) { bs.add(b); cs.add(256 + n); n++; }
        }
        for (int i = 0; i < bs.size(); i++) byteToChar[bs.get(i)] = (char) (int) cs.get(i);
    }

    private static List<String> readLines(InputStream in) throws IOException {
        List<String> out = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8), 1 << 16)) {
            String line;
            while ((line = r.readLine()) != null) out.add(line);
        }
        return out;
    }

    /** Pipeline normalization: trim/collapse whitespace and add a leading space. */
    public static String normalizePrompt(String prompt) {
        String p = prompt == null ? "" : prompt.strip();
        if (p.isEmpty()) return "";
        return " " + WS.matcher(p).replaceAll(" ");
    }

    /** Encode a normalized prompt (no BOS/EOS) into token ids. */
    public List<Integer> encode(String text) {
        List<Integer> ids = new ArrayList<>();
        Matcher m = PRETOK.matcher(text);
        while (m.find()) {
            String piece = m.group();
            byte[] utf8 = piece.getBytes(StandardCharsets.UTF_8);
            StringBuilder sb = new StringBuilder(utf8.length);
            for (byte b : utf8) sb.append(byteToChar[b & 255]);
            bpe(sb.toString(), ids);
        }
        return ids;
    }

    private void bpe(String token, List<Integer> out) {
        int[] cached = cache.get(token);
        if (cached != null) { for (int id : cached) out.add(id); return; }
        List<String> syms = new ArrayList<>(token.length());
        for (int i = 0; i < token.length(); i++) syms.add(String.valueOf(token.charAt(i)));
        while (syms.size() > 1) {
            int best = Integer.MAX_VALUE, bestIdx = -1;
            for (int i = 0; i + 1 < syms.size(); i++) {
                Integer r = ranks.get(syms.get(i) + "\u0000" + syms.get(i + 1));
                if (r != null && r < best) { best = r; bestIdx = i; }
            }
            if (bestIdx < 0) break;
            String a = syms.get(bestIdx), b = syms.get(bestIdx + 1);
            List<String> next = new ArrayList<>(syms.size());
            for (int i = 0; i < syms.size(); ) {
                if (i + 1 < syms.size() && syms.get(i).equals(a) && syms.get(i + 1).equals(b)) {
                    next.add(a + b); i += 2;
                } else { next.add(syms.get(i)); i++; }
            }
            syms = next;
        }
        int[] res = new int[syms.size()];
        for (int i = 0; i < syms.size(); i++) {
            Integer id = vocab.get(syms.get(i));
            if (id == null) throw new IllegalStateException("token missing from vocab: " + syms.get(i));
            res[i] = id;
            out.add(id);
        }
        if (cache.size() < 4096) cache.put(token, res);
    }

    /** Full model input: BOS, up to 190 tokens, EOS, pad to 192 with 0. */
    public int[] encodeForModel(String prompt) {
        int[] arr = new int[MAX_LEN];
        List<Integer> ids = encode(normalizePrompt(prompt));
        int n = Math.min(ids.size(), MAX_LEN - 2);
        arr[0] = BOS_ID;
        for (int i = 0; i < n; i++) arr[1 + i] = ids.get(i);
        arr[1 + n] = EOS_ID;
        return arr;
    }
}
