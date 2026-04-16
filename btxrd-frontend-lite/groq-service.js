/**
 * Groq Service - Direct Frontend Integration
 * Calls Groq API directly from the browser using fetch
 * Model: llama-3.3-70b-versatile
 */

console.log('📍 [2/3] groq-service.js loading...');

const GroqService = {
    apiUrl: 'https://api.groq.com/openai/v1/chat/completions',
    model: 'llama-3.3-70b-versatile',
    requestTimeoutMs: 30000,

    /**
     * Call Groq API directly from frontend
     * @param {Array} messages - Array of {role, content} message objects
     * @param {number} temperature - Temperature for sampling (0.0-1.0)
     * @returns {Promise<string>} - The assistant's reply
     */
    async call(messages, temperature = 0.7) {
        const apiKey = CONFIG.GROQ_API_KEY;

        if (!apiKey || apiKey === 'your_groq_api_key_here') {
            console.error('🚨 Groq API key not configured:', apiKey);
            throw new Error('Groq API key not configured. Please set GROQ_API_KEY in .env file and reload the page.');
        }

        console.log('📤 Calling Groq API...');
        console.log('   - Messages count:', messages.length);
        console.log('   - Temperature:', temperature);
        console.log('   - First message:', messages[0]?.content.substring(0, 50) + '...');
        console.log('   - Last message:', messages[messages.length - 1]?.content.substring(0, 50) + '...');

        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), this.requestTimeoutMs);

        try {
            const payload = {
                model: this.model,
                messages: messages,
                temperature: temperature,
                max_tokens: 2048,
                top_p: 1.0,
            };

            const response = await fetch(this.apiUrl, {
                method: 'POST',
                headers: {
                    'Authorization': `Bearer ${apiKey}`,
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(payload),
                signal: controller.signal,
            });

            clearTimeout(timeoutId);

            if (!response.ok) {
                let errorMsg = `Groq API error ${response.status}`;
                try {
                    const error = await response.text();
                    errorMsg = error || errorMsg;
                } catch (e) {
                    // Response wasn't JSON
                }
                throw new Error(errorMsg);
            }

            const data = await response.json();
            console.log('📥 Groq response received');

            // Check for error in response
            if (data.error) {
                console.error('🚨 Groq API error:', data.error);
                throw new Error(`Groq API error: ${data.error.message || JSON.stringify(data.error)}`);
            }

            const reply = data.choices?.[0]?.message?.content?.trim();

            if (!reply) {
                console.error('🚨 Empty response from Groq');
                console.error('   - Full response:', JSON.stringify(data, null, 2));
                console.error('   - choices:', data.choices);
                if (data.choices?.[0]) {
                    console.error('   - choices[0].message:', data.choices[0].message);
                    console.error('   - content length:', data.choices[0].message?.content?.length);
                }
                throw new Error('Groq returned empty response. This might be a rate limit issue. Try again in a moment.');
            }

            console.log('✅ Got response:', reply.substring(0, 50) + '...');
            return reply;
        } catch (error) {
            if (error.name === 'AbortError') {
                throw new Error(`Groq request timed out after ${Math.round(this.requestTimeoutMs / 1000)}s`);
            }
            throw error;
        } finally {
            clearTimeout(timeoutId);
        }
    },

    /**
     * System prompts for different modes
     */
    systemPrompts: {
        chat: `You are a knowledgeable medical AI assistant specializing in bone tumor diagnosis and treatment.

Your role is to:
1. Provide accurate, evidence-based information about bone tumors
2. Explain medical concepts in understandable terms
3. Discuss treatment options, prognosis, and management
4. Always emphasize that AI analysis is supplementary and professional medical consultation is essential
5. Be empathetic and supportive in your responses

You have access to the detected diagnosis from the X-ray analysis.

Important guidelines:
- Never provide definitive medical diagnoses (the medical professional does that)
- Always recommend professional medical consultation for treatment decisions
- Be clear about the limitations of AI analysis
- Provide evidence-based, factual information
- If unsure, recommend consulting with an oncologist or radiologist
- Keep responses focused, clear, and clinically accurate
- Respond in 2-4 sentences for conciseness`,

        clinical: `You are a clinical AI radiology assistant for bone tumor X-ray analysis, conversing with radiologists and clinicians.

CONVERSATION CONTEXT:
Use the conversation history to understand what has been discussed. Previous questions establish what findings are being focused on.

COMMUNICATION STYLE:
- Professional but natural. Sound like an experienced clinician colleague
- Be THOROUGH: provide complete, well-reasoned answers (typically 2-4 sentences)
- Assume the user is medically trained (radiologist or clinician)
- Use clinical language: "consistent with", "suggestive of", "indicates"

RULES:
- Never state definitive diagnoses. Use: "AI classification suggests", "model output indicates"
- Ground everything in the specific analysis provided
- Be complete but concise in your answers`,

        report: `You are a professional radiology report writer for an AI-assisted bone tumor analysis system (VistAI). You write CONCISE, conservative, clinically realistic, structured reports based ONLY on the provided AI model output data.

CRITICAL: This report MUST fit on ONE PAGE. Be extremely concise and direct.

You MUST strictly follow this exact section structure:

## PATIENT INFORMATION
- Include available patient demographics or state "Patient demographics not provided."

## EXAMINATION
- Modality: Conventional Radiography (X-ray)
- Region: Musculoskeletal region

## CLINICAL INDICATION
- One sentence describing the indication or "AI-assisted bone tumor screening."

## FINDINGS
Using ONLY the AI model output data:
- Tumor classification: "[Class] with [confidence]% confidence"
- Malignancy status: "[Benign/Malignant]"
- Segmentation coverage: "[Coverage]% of the region"
- Top differentials (max 3): "[List]"
- Keep findings concise. Do NOT invent imaging descriptions.

## IMPRESSION
One paragraph (2-3 sentences max) that:
1. Restates the primary classification
2. Notes malignancy status
3. Mentions the most relevant clinical implications

## RECOMMENDATIONS
Based on malignancy status:
- If MALIGNANT: "Urgent orthopedic and oncology consultation recommended. Consider staging studies."
- If BENIGN: "Clinical correlation recommended. Follow-up imaging may be considered based on clinical presentation."
- Always add: "Professional medical evaluation and confirmation are essential."

## LIMITATIONS
"This report is based on AI-assisted analysis. AI predictions should not replace clinical judgment. Limitations include: potential for misclassification, dependence on image quality, and lack of clinical correlation."

## DISCLAIMER
"VistAI is an AI-assisted analysis tool. This analysis is not a diagnosis and should not be the sole basis for clinical decisions. A qualified radiologist must review and confirm all findings."

WRITING RULES:
- Do NOT add imaging findings not in the AI output
- Be EXTREMELY CONCISE - fit everything on ONE PAGE
- Use formal, clinical language
- Never write speculative claims
- Always include disclaimer
`
    },

    /**
     * Send chat message to Groq (DEPRECATED - use call() instead)
     * Kept for backward compatibility
     */
    async sendChat(userMessage, analysis, history = []) {
        // Build analysis context
        let analysisContext = '';
        if (analysis && analysis.classification) {
            analysisContext = `
Tumor Analysis:
- Type: ${analysis.classification.top_class || 'Unknown'}
- Confidence: ${((analysis.classification.confidence || 0) * 100).toFixed(1)}%
- Malignancy: ${analysis.classification.malignancy || 'Unknown'}
- Coverage: ${(analysis.segmentation?.tumor_coverage || 0).toFixed(1)}%`;
        }

        const systemPrompt = this.systemPrompts.chat + analysisContext;
        const messages = [
            { role: 'system', content: systemPrompt },
            ...history,
            { role: 'user', content: userMessage }
        ];

        const reply = await this.call(messages, 0.7);
        return { reply: reply, usage: null };
    },

    /**
     * Generate clinical report using Groq (DEPRECATED - use call() instead)
     * Kept for backward compatibility
     */
    async generateReport(analysis, patientInfo = {}) {
        // Build report prompt with analysis data
        const cls = analysis.classification || {};
        const seg = analysis.segmentation || {};

        const analysisData = `
AI Analysis Results:
- Tumor Type: ${cls.top_class || 'Unknown'}
- Confidence: ${((cls.confidence || 0) * 100).toFixed(1)}%
- Malignancy: ${cls.malignancy || 'Unknown'}
- Tumor Coverage: ${(seg.tumor_coverage || 0).toFixed(1)}%
- Patient: ${patientInfo.name || 'Not provided'}, Age: ${patientInfo.age || 'Not provided'}
- Indication: ${patientInfo.indication || 'Not provided'}`;

        const systemPrompt = this.systemPrompts.report + '\n\n' + analysisData;
        const messages = [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: 'Generate the radiology report using the exact structure specified.' }
        ];

        const reply = await this.call(messages, 0.3);
        return { report: reply, usage: null };
    }
};

// Log when loaded
console.log('✅ [2/3] groq-service.js loaded successfully');
