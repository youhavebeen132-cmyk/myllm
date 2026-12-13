// Secure server-side endpoint: the OpenAI API key stays on the hosting server.
export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Use POST for chat messages." });
  if (!process.env.OPENAI_API_KEY) return res.status(500).json({ error: "The site owner has not added OPENAI_API_KEY in the hosting settings." });
  const messages = Array.isArray(req.body?.messages) ? req.body.messages : [];
  if (!messages.length) return res.status(400).json({ error: "Please send a message first." });
  const safe = messages.slice(-20).map(m => ({
    role: m.role === "assistant" ? "assistant" : "user",
    content: String(m.content || "").slice(0, 8000)
  }));
  try {
    const upstream = await fetch("https://api.openai.com/v1/responses", {
      method: "POST",
      headers: { "Authorization": `Bearer ${process.env.OPENAI_API_KEY}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        model: process.env.OPENAI_MODEL || "gpt-4.1-mini",
        instructions: "You are CJ, a friendly, careful AI assistant. Explain maths and coding clearly, step by step, for a learner. Be honest about uncertainty. Do not claim to have run code unless you actually did.",
        input: safe.map(m => ({ role: m.role, content: [{ type: "input_text", text: m.content }] }))
      })
    });
    const data = await upstream.json();
    if (!upstream.ok) return res.status(upstream.status).json({ error: data.error?.message || "OpenAI request failed." });
    const reply = (data.output || []).flatMap(item => item.content || []).filter(c => c.type === "output_text").map(c => c.text).join("\n");
    return res.status(200).json({ reply });
  } catch (e) {
    return res.status(500).json({ error: "Could not reach the AI service. " + e.message });
  }
}