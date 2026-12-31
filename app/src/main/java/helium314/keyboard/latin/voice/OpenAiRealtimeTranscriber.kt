package helium314.keyboard.latin.voice

import android.util.Base64
import android.util.Log
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit

/**
 * Streams microphone audio to OpenAI's realtime transcription and reports the text as it comes back.
 * Audio is 16 kHz PCM from the recorder, resampled to the 24 kHz the realtime API expects.
 * The API does not detect the end of speech here, so the dictation is committed when recording stops.
 */
class OpenAiRealtimeTranscriber(
    private val apiKey: String,
    private val onPartial: (String) -> Unit,
    private val onFinal: (String) -> Unit,
    private val onError: (String) -> Unit,
) {
    private val client = OkHttpClient.Builder()
        .readTimeout(0, TimeUnit.MILLISECONDS)
        .pingInterval(20, TimeUnit.SECONDS)
        .build()

    private val lock = Any()
    private var socket: WebSocket? = null
    private var ready = false
    private var closed = false
    private var finishing = false
    private var delivered = false
    private val pendingAudio = ArrayList<String>()
    private val committed = StringBuilder()
    private val current = StringBuilder()

    private val listener = object : WebSocketListener() {
        override fun onOpen(webSocket: WebSocket, response: Response) {
            val update = JSONObject()
                .put("type", "session.update")
                .put(
                    "session",
                    JSONObject()
                        .put("type", "transcription")
                        .put(
                            "audio",
                            JSONObject().put(
                                "input",
                                JSONObject()
                                    .put("format", JSONObject().put("type", "audio/pcm").put("rate", OUTPUT_RATE))
                                    .put("transcription", JSONObject().put("model", MODEL))
                                    .put("turn_detection", JSONObject.NULL)
                            )
                        )
                )
            webSocket.send(update.toString())
            synchronized(lock) {
                ready = true
                pendingAudio.forEach { webSocket.send(it) }
                pendingAudio.clear()
            }
        }

        override fun onMessage(webSocket: WebSocket, text: String) {
            try {
                handleEvent(JSONObject(text))
            } catch (e: Exception) {
                Log.w(TAG, "Bad realtime event", e)
            }
        }

        override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
            Log.w(TAG, "Realtime connection failed", t)
            val deliverNow = synchronized(lock) { !delivered && !finishing }
            if (deliverNow) {
                val code = response?.code?.let { " (HTTP $it)" } ?: ""
                fail("Connection failed$code: ${t.message ?: "unknown"}")
            } else {
                deliverFinal(fullText())
            }
        }
    }

    fun start() {
        val request = Request.Builder()
            .url("wss://api.openai.com/v1/realtime?intent=transcription")
            .addHeader("Authorization", "Bearer $apiKey")
            .build()
        socket = client.newWebSocket(request, listener)
    }

    /** Sends one chunk of 16 kHz, 16-bit mono PCM. Chunks before the connection is ready are queued. */
    fun sendPcm16k(buffer: ByteArray, length: Int) {
        val audio = resample16kTo24k(buffer, length)
        if (audio.isEmpty()) return
        val message = JSONObject()
            .put("type", "input_audio_buffer.append")
            .put("audio", Base64.encodeToString(audio, Base64.NO_WRAP))
            .toString()
        synchronized(lock) {
            if (closed || finishing) return
            if (ready) {
                socket?.send(message)
            } else if (pendingAudio.size < MAX_PENDING_CHUNKS) {
                pendingAudio.add(message)
            }
        }
    }

    /** Ends the dictation: the server transcribes what was sent and reports the final text. */
    fun finish() {
        synchronized(lock) {
            if (closed || finishing) return
            finishing = true
            if (ready) socket?.send("""{"type":"input_audio_buffer.commit"}""")
        }
        Thread {
            Thread.sleep(FINISH_TIMEOUT_MS)
            deliverFinal(fullText())
        }.start()
    }

    fun close() {
        synchronized(lock) {
            if (closed) return
            closed = true
        }
        socket?.close(1000, null)
    }

    private fun handleEvent(event: JSONObject) {
        when (event.optString("type")) {
            "conversation.item.input_audio_transcription.delta" -> {
                current.append(event.optString("delta"))
                if (!isFinishing()) onPartial(fullText())
            }
            "conversation.item.input_audio_transcription.completed" -> {
                val transcript = event.optString("transcript")
                if (committed.isNotEmpty() && transcript.isNotEmpty()) committed.append(' ')
                committed.append(transcript)
                current.clear()
                if (isFinishing()) deliverFinal(committed.toString().trim()) else onPartial(fullText())
            }
            "conversation.item.input_audio_transcription.failed", "error" -> {
                Log.w(TAG, "Realtime error: $event")
                // show OpenAI's own message so the cause is visible on the phone
                val detail = event.optJSONObject("error")?.optString("message")?.takeIf { it.isNotBlank() }
                    ?: event.optString("type")
                fail("Voice error: $detail")
            }
        }
    }

    private fun isFinishing(): Boolean = synchronized(lock) { finishing }

    private fun fullText(): String {
        val parts = listOf(committed.toString(), current.toString()).filter { it.isNotBlank() }
        return parts.joinToString(" ").trim()
    }

    private fun fail(message: String) {
        val report = synchronized(lock) {
            if (delivered) false else { delivered = true; true }
        }
        if (report) {
            close()
            onError(message)
        }
    }

    private fun deliverFinal(text: String) {
        val report = synchronized(lock) {
            if (delivered) false else { delivered = true; true }
        }
        if (report) {
            close()
            onFinal(text)
        }
    }

    companion object {
        private const val TAG = "OpenAiRealtime"
        private const val MODEL = "gpt-live-transcribe"
        private const val OUTPUT_RATE = 24000
        private const val FINISH_TIMEOUT_MS = 8000L
        private const val MAX_PENDING_CHUNKS = 400

        /** Linear resampling of 16-bit little-endian mono PCM from 16 kHz to 24 kHz. */
        internal fun resample16kTo24k(src: ByteArray, length: Int): ByteArray {
            val n = length / 2
            if (n < 2) return ByteArray(0)
            val m = n * 3 / 2
            val out = ByteArray(m * 2)
            for (i in 0 until m) {
                val pos = i * 2.0 / 3.0
                val i0 = pos.toInt().coerceAtMost(n - 1)
                val i1 = (i0 + 1).coerceAtMost(n - 1)
                val frac = pos - i0
                val s0 = (src[2 * i0].toInt() and 0xff) or (src[2 * i0 + 1].toInt() shl 8)
                val s1 = (src[2 * i1].toInt() and 0xff) or (src[2 * i1 + 1].toInt() shl 8)
                val v = (s0 + (s1 - s0) * frac).toInt()
                out[2 * i] = (v and 0xff).toByte()
                out[2 * i + 1] = ((v shr 8) and 0xff).toByte()
            }
            return out
        }
    }
}

/** Cleans up a dictated transcript with OpenAI's chat endpoint. Returns null if the request fails. */
object OpenAiCleanup {
    private val client = OkHttpClient.Builder()
        .callTimeout(20, TimeUnit.SECONDS)
        .build()

    fun clean(apiKey: String, text: String): String? {
        val body = JSONObject()
            .put("model", "gpt-4o-mini")
            .put(
                "messages",
                JSONArray()
                    .put(
                        JSONObject()
                            .put("role", "system")
                            .put(
                                "content",
                                "Clean up this dictated text: fix punctuation and capitalization, remove filler words such as um and uh, " +
                                    "and keep the meaning and the language exactly. Reply with only the cleaned text."
                            )
                    )
                    .put(JSONObject().put("role", "user").put("content", text))
            )
            .toString()
        val request = Request.Builder()
            .url("https://api.openai.com/v1/chat/completions")
            .addHeader("Authorization", "Bearer $apiKey")
            .post(body.toRequestBody("application/json".toMediaType()))
            .build()
        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) return null
            val json = JSONObject(response.body?.string() ?: return null)
            return json.getJSONArray("choices").getJSONObject(0)
                .getJSONObject("message").getString("content").trim()
        }
    }
}
