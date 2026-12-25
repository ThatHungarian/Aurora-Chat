package com.freebuff.aurora;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * ByteLevel BPE tokenizer for Aurora2.5-400M-A20M (vocab 16384).
 * Pre-tokenization: Digits (each ASCII digit alone), then GPT-2 ByteLevel regex.
 * BOS=0, EOS=1 (also 0), PAD=2.
 */
public final class ChatTokenizer {
    public static final int BOS_ID = 0, EOS_ID = 1, PAD_ID = 2, VOCAB = 16384;

    private final String[] idToTok;
    private final Map<String, Integer> vocab;
    private final Map<String, Integer> ranks;
    private final char[] byteToChar = new char[256];
    private final int[] charToByte = new int[65536];
    private final Map<String, int[]> cache = new HashMap<>();
    private final byte[][] tokenBytes = new byte[VOCAB][];

    public ChatTokenizer(InputStream vocabIn, InputStream mergesIn) throws IOException {
        List<String> toks = readLines(vocabIn);
        if (toks.size() != VOCAB) throw new IOException("chat vocab size " + toks.size());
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
        // GPT-2 bytes_to_unicode
        boolean[] direct = new boolean[256];
        List<Integer> bs = new ArrayList<>();
        for (int b = '!'; b <= '~'; b++) { bs.add(b); direct[b] = true; }
        for (int b = 0xA1; b <= 0xAC; b++) { bs.add(b); direct[b] = true; }
        for (int b = 0xAE; b <= 0xFF; b++) { bs.add(b); direct[b] = true; }
        for (int b = 0; b < 256; b++) {
            if (!direct[b]) bs.add(b);
        }
        int n = 0;
        for (int b : bs) {
            int c = direct[b] ? b : 256 + n++;
            byteToChar[b] = (char) c;
            charToByte[c] = b;
        }
        for (int i = 0; i < 65536; i++) if (charToByte[i] == 0 && !(i == 0)) charToByte[i] = -1;
        charToByte[0] = -1;
        for (int i = 0; i < VOCAB; i++) tokenBytes[i] = decodeToken(idToTok[i]);
    }

    private byte[] decodeToken(String t) {
        ByteArrayOutputStream bo = new ByteArrayOutputStream(t.length());
        for (int i = 0; i < t.length(); i++) {
            char c = t.charAt(i);
            int b = c < 65536 ? charToByte[c] : -1;
            if (b >= 0) bo.write(b);
            else {
                byte[] raw = String.valueOf(c).getBytes(StandardCharsets.UTF_8);
                bo.write(raw, 0, raw.length);
            }
        }
        return bo.toByteArray();
    }

    private static List<String> readLines(InputStream in) throws IOException {
        List<String> out = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8), 1 << 16)) {
            String line;
            while ((line = r.readLine()) != null) out.add(line);
        }
        return out;
    }

    // ---------------- encoding ----------------
    public List<Integer> encode(String text) {
        List<Integer> ids = new ArrayList<>();
        if (text == null) return ids;
        int n = text.length();
        int start = 0, i = 0;
        while (i < n) {
            char c = text.charAt(i);
            if (c >= '0' && c <= '9') {
                if (i > start) byteLevel(text.substring(start, i), ids);
                String one = String.valueOf(c);
                int[] r = bpeCached(one);
                for (int id : r) ids.add(id);
                i++;
                start = i;
            } else {
                i++;
            }
        }
        if (start < n) byteLevel(text.substring(start), ids);
        return ids;
    }

    private static boolean isWs(int cp) { return Character.isWhitespace(cp); }
    private static boolean isLetter(int cp) { return Character.isLetter(cp); }
    private static boolean isNumber(int cp) {
        if (Character.isDigit(cp)) return true;
        int t = Character.getType(cp);
        return t == Character.OTHER_NUMBER || t == Character.LETTER_NUMBER;
    }
    private static boolean isOther(int cp) { return !isWs(cp) && !isLetter(cp) && !isNumber(cp); }

    private void byteLevel(String s, List<Integer> ids) {
        int n = s.length(), i = 0;
        while (i < n) {
            // contractions: 's 't 're 've 'm 'll 'd
            if (s.charAt(i) == '\'') {
                int cl = 0;
                if (matchAt(s, i, "'s") || matchAt(s, i, "'t") || matchAt(s, i, "'m") || matchAt(s, i, "'d")) cl = 2;
                else if (matchAt(s, i, "'re") || matchAt(s, i, "'ve") || matchAt(s, i, "'ll")) cl = 3;
                if (cl > 0) { piece(s.substring(i, i + cl), ids); i += cl; continue; }
            }
            int cp = s.codePointAt(i);
            boolean space = (cp == ' ');
            int k = i + (space ? 1 : 0);
            if (k < n) {
                int cpk = s.codePointAt(k);
                int type = isLetter(cpk) ? 1 : (isNumber(cpk) ? 2 : (isOther(cpk) ? 3 : 0));
                if (type != 0) {
                    int e = k;
                    while (e < n) {
                        int q = s.codePointAt(e);
                        boolean ok = type == 1 ? isLetter(q) : (type == 2 ? isNumber(q) : isOther(q));
                        if (!ok) break;
                        e += Character.charCount(q);
                    }
                    piece(s.substring(i, e), ids);
                    i = e;
                    continue;
                }
            }
            if (isWs(cp)) {
                int e = i;
                while (e < n) {
                    int q = s.codePointAt(e);
                    if (!isWs(q)) break;
                    e += Character.charCount(q);
                }
                if (e < n) {
                    // \s+(?!\S): leave the last whitespace char for the next match if the run has >= 2 chars
                    int lastLen = Character.charCount(s.codePointBefore(e));
                    if (e - lastLen > i) e -= lastLen;
                }
                piece(s.substring(i, e), ids);
                i = e;
                continue;
            }
            // should not happen: single char as other
            piece(s.substring(i, i + Character.charCount(cp)), ids);
            i += Character.charCount(cp);
        }
    }

    private static boolean matchAt(String s, int i, String t) {
        if (!s.startsWith(t, i)) return false;
        int end = i + t.length();
        if (end < s.length()) {
            int cp = s.codePointAt(end);
            if (isLetter(cp)) return false; // regex would still match (no boundary), keep matching as HF does
        }
        return true;
    }

    private void piece(String piece, List<Integer> ids) {
        byte[] utf8 = piece.getBytes(StandardCharsets.UTF_8);
        char[] enc = new char[utf8.length];
        for (int i = 0; i < utf8.length; i++) enc[i] = byteToChar[utf8[i] & 255];
        String tok = new String(enc);
        int[] r = bpeCached(tok);
        for (int id : r) ids.add(id);
    }

    private int[] bpeCached(String token) {
        int[] c = cache.get(token);
        if (c != null) return c;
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
        }
        if (cache.size() < 8192) cache.put(token, res);
        return res;
    }

    // ---------------- decoding ----------------
    public byte[] tokenBytes(int id) { return tokenBytes[id]; }

    public String decode(List<Integer> ids) {
        ByteArrayOutputStream bo = new ByteArrayOutputStream();
        for (int id : ids) {
            byte[] b = tokenBytes[id];
            bo.write(b, 0, b.length);
        }
        return new String(bo.toByteArray(), StandardCharsets.UTF_8);
    }

    /** Incremental UTF-8 decoder for streaming tokens. */
    public static final class Stream {
        private byte[] pending = new byte[4];
        private int plen = 0;

        public String push(int id, ChatTokenizer tok) {
            byte[] tb = tok.tokenBytes(id);
            byte[] all = new byte[plen + tb.length];
            System.arraycopy(pending, 0, all, 0, plen);
            System.arraycopy(tb, 0, all, plen, tb.length);
            int len = all.length;
            // find the start of the last (possibly incomplete) UTF-8 sequence
            int i = len - 1;
            while (i >= 0 && (all[i] & 0xC0) == 0x80) i--;
            int cut = len;
            if (i >= 0) {
                int b = all[i] & 0xFF;
                int need = b < 0x80 ? 1 : ((b & 0xE0) == 0xC0 ? 2 : ((b & 0xF0) == 0xE0 ? 3 : ((b & 0xF8) == 0xF0 ? 4 : 1)));
                if (len - i < need) cut = i;
            }
            plen = 0;
            if (cut < len) {
                int rem = len - cut;
                if (rem > pending.length) pending = new byte[rem];
                System.arraycopy(all, cut, pending, 0, rem);
                plen = rem;
            }
            return new String(all, 0, cut, StandardCharsets.UTF_8);
        }

        public String flush(ChatTokenizer tok) {
            if (plen == 0) return "";
            String s = new String(pending, 0, plen, StandardCharsets.UTF_8);
            plen = 0;
            return s;
        }
    }
}
