/**
 * VistAI Frontend Lite - App Logic
 * Combines: API client + app state + event handlers + rendering
 * No dependencies - pure vanilla JavaScript
 */

console.log('📍 [3/3] app.js loading...');

// ============================================================================
// API CLIENT
// ============================================================================

function clampNumber(value, min, max) {
    const n = Number(value);
    if (!Number.isFinite(n)) return min;
    return Math.min(max, Math.max(min, n));
}

function imageFromUrl(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error('Failed to load image for demo visualization'));
        img.src = url;
    });
}

function toDataUrl(canvas) {
    return canvas.toDataURL('image/png');
}

// REMOVED: buildDemoVisualizationAssets
// This function was generating fake visualizations with hardcoded circles.
// We now use REAL data from the backend API instead.
// The backend returns actual PNG files for:
// - mask_url: segmentation mask
// - overlay_url: mask overlaid on original image
// - gradcam_url: grad-cam heatmap visualization

const API = {
    base: CONFIG.API_BASE_URL,
    requestTimeoutMs: CONFIG.REQUEST_TIMEOUT_MS || 25000,

    // Demo mode flag (set to true to test without backend)
    DEMO_MODE: false,

    /**
     * Generic fetch wrapper with error handling
     */
    async request(path, options = {}) {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), this.requestTimeoutMs);

        try {
            const url = `${this.base}${path}`;
            const response = await fetch(url, {
                ...options,
                signal: controller.signal,
                headers: {
                    'Content-Type': 'application/json',
                    ...options.headers,
                },
            });

            clearTimeout(timeoutId);

            if (!response.ok) {
                let detail = `API error ${response.status}`;
                try {
                    const json = await response.json();
                    detail = json.detail || detail;
                } catch (e) {
                    // Response was not JSON
                }
                throw new Error(detail);
            }

            // Handle empty responses
            const contentType = response.headers.get('content-type');
            if (!contentType || !contentType.includes('application/json')) {
                return null;
            }

            return await response.json();
        } catch (error) {
            clearTimeout(timeoutId);
            if (error.name === 'AbortError') {
                throw new Error(`Request timed out after ${Math.round(this.requestTimeoutMs / 1000)}s`);
            }
            console.error('API Error:', error);
            throw error;
        }
    },

    /**
     * POST /api/upload - Upload X-ray image
     */
    async uploadImage(file) {
        if (!file) throw new Error('No file provided');
        if (file.size > CONFIG.MAX_FILE_SIZE_MB * 1024 * 1024) {
            throw new Error(`File too large. Max: ${CONFIG.MAX_FILE_SIZE_MB}MB`);
        }
        if (!CONFIG.ALLOWED_MIME_TYPES.includes(file.type)) {
            throw new Error(`Unsupported file type: ${file.type}. Allowed: PNG, JPG, WebP`);
        }

        // Demo mode - simulate upload
        if (this.DEMO_MODE) {
            console.log('✓ DEMO MODE: Simulating upload for', file.name);
            return new Promise(resolve => {
                setTimeout(() => {
                    resolve({
                        image_id: 'demo_' + Math.random().toString(36).substr(2, 9),
                        filename: file.name,
                    });
                }, 1500);
            });
        }

        // Try to upload to backend
        const formData = new FormData();
        formData.append('file', file);

        try {
            console.log(`📤 Uploading to ${this.base}/api/upload...`);
            const response = await fetch(`${this.base}/api/upload`, {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                console.error(`Backend returned ${response.status}:`, response.statusText);
                const json = await response.json().catch(() => ({}));
                throw new Error(json.detail || `Upload failed with status ${response.status}`);
            }

            const result = await response.json();
            console.log('✓ Upload successful:', result);
            return result;
        } catch (err) {
            // If network error, suggest enabling demo mode
            if (err.message.includes('Failed to fetch')) {
                console.error('❌ Network error - backend not reachable at', this.base);
                throw new Error(`Cannot reach backend at ${this.base}. Enable demo mode or start the backend.`);
            }
            throw err;
        }
    },

    /**
     * POST /api/inference - Run classification/segmentation
     */
    async runInference(imageId, intent = 'full', previewUrl = null) {
        if (this.DEMO_MODE) {
            console.warn('⚠️  DEMO MODE: Backend not available. Use real backend for actual visualizations.');
            console.log('To start backend: cd btxrd-backend && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000');

            // Return dummy data WITHOUT fake visualizations
            // This will show missing image errors, which is appropriate for demo mode
            const baseResponse = {
                image_id: imageId,
                classification: null,
                segmentation: null,
                cls_gradcam_url: null,
                original_url: previewUrl || '',
            };

            if (intent === 'classification' || intent === 'full') {
                baseResponse.classification = {
                    top_class: 'osteosarcoma',
                    confidence: 0.892,
                    malignancy: 'malignant',
                    probabilities: {
                        osteosarcoma: 0.892,
                        'giant cell tumor': 0.047,
                        osteochondroma: 0.021,
                        osteofibroma: 0.014,
                        'simple bone cyst': 0.009,
                        'other mt': 0.007,
                        'other bt': 0.005,
                        'multiple osteochondromas': 0.003,
                        'synovial osteochondroma': 0.002,
                    },
                    top5: [
                        { class: 'osteosarcoma', probability: 0.892 },
                        { class: 'giant cell tumor', probability: 0.047 },
                        { class: 'osteochondroma', probability: 0.021 },
                        { class: 'osteofibroma', probability: 0.014 },
                        { class: 'simple bone cyst', probability: 0.009 },
                    ],
                };
                baseResponse.cls_gradcam_url = null;  // No fake visualization
            }

            if (intent === 'segmentation' || intent === 'full') {
                baseResponse.segmentation = {
                    mask_url: null,  // No fake visualization - backend will return real URL
                    overlay_url: null,
                    gradcam_url: null,
                    tumor_coverage: 0,
                };
            }

            return new Promise(resolve => setTimeout(() => resolve(baseResponse), 1200));
        }

        return this.request('/api/inference', {
            method: 'POST',
            body: JSON.stringify({ image_id: imageId, intent }),
        });
    },

    /**
     * POST /api/chat - Get LLM response
     */
    async sendChat(imageId, message, analysis, history = []) {
        // Convert history to ChatMessage format for API
        const historyMessages = history.map(msg => ({
            role: msg.role,
            content: msg.content
        }));

        // POST to backend chat endpoint
        return this.request('/api/chat', {
            method: 'POST',
            body: JSON.stringify({
                image_id: imageId,
                message: message,
                analysis: analysis,
                history: historyMessages
            })
        });
    },

    /**
     * POST /api/report - Generate radiology report
     */
    async generateReport(imageId, analysis, patientInfo = {}) {
        // POST to backend report endpoint
        return this.request('/api/report', {
            method: 'POST',
            body: JSON.stringify({
                image_id: imageId,
                analysis: analysis,
                case_id: patientInfo.caseId || null,
                patient_name: patientInfo.name || null,
                patient_age: patientInfo.age ? parseInt(patientInfo.age) : null,
                clinical_indication: patientInfo.indication || null
            })
        });
    },

    /**
     * GET /health - Check if backend is ready
     */
    async checkHealth() {
        return this.request('/health');
    },

    /**
     * Resolve file URL
     */
    fileUrl(path) {
        if (!path) return '';
        if (path.startsWith('data:') || path.startsWith('blob:')) return path;
        if (path.startsWith('http')) return path;
        return `${this.base}${path}`;
    },
};

// ============================================================================
// APP LOGIC
// ============================================================================

const App = {

    /**
     * Initialize Alpine.js store on page load
     */
    init() {
        if (API.DEMO_MODE) {
            return;
        }

        // Check backend is ready
        API.checkHealth()
            .then(health => {
                if (!health.models_loaded) {
                    console.warn('Models still loading on backend');
                }
            })
            .catch(err => {
                console.error('Backend not ready:', err);
            });
    },

    // ========================================================================
    // EVENT HANDLERS
    // ========================================================================

    /**
     * Handle file upload (drag-drop or file input)
     */
    async handleFileUpload(file) {
        if (!file) return;

        this.error = null;
        this.loading = true;

        try {
            // Read file as data URL
            const imageUrl = await new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = e => resolve(e.target.result);
                reader.onerror = () => reject(new Error('Failed to read file'));
                reader.readAsDataURL(file);
            });

            // Set preview immediately
            this.imageUrl = imageUrl;
            console.log('Image preview loaded, size:', imageUrl.length, 'bytes');

            // Upload to backend (with a slight delay for UX)
            await new Promise(r => setTimeout(r, 500));

            console.log('Uploading file:', file.name, file.type, file.size, 'bytes to', API.base);
            const result = await API.uploadImage(file);

            console.log('Upload response:', result);
            this.imageId = result.image_id;
            this.fileName = result.filename;
            this.step = 'intent';
            console.log('Upload successful, moving to intent step, imageId:', this.imageId);
        } catch (err) {
            console.error('Upload error:', err);
            const isNetworkError = err.message.includes('Failed to fetch');
            const msg = isNetworkError
                ? `Cannot connect to backend at ${API.base}. Start the backend with: cd btxrd-backend && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`
                : err.message;
            this.error = `Upload failed: ${msg}`;

            // Scroll error into view
            setTimeout(() => {
                const elem = document.querySelector('[x-text="error"]');
                if (elem) elem.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }, 100);
        } finally {
            this.loading = false;
        }
    },

    /**
     * Handle intent selection
     */
    async selectIntent(intent) {
        this.intent = intent;
        this.step = 'analyzing';
        this.error = null;

        try {
            const result = await API.runInference(this.imageId, intent, this.imageUrl);

            // LOG THE ACTUAL BACKEND RESPONSE
            console.group('📊 INFERENCE RESULT FROM BACKEND');
            console.log('Full response:', result);
            if (result.segmentation) {
                console.log('Segmentation data:', {
                    mask_url: result.segmentation.mask_url,
                    overlay_url: result.segmentation.overlay_url,
                    gradcam_url: result.segmentation.gradcam_url,
                    tumor_coverage: result.segmentation.tumor_coverage,
                });
            }
            if (result.classification) {
                console.log('Classification data:', {
                    top_class: result.classification.top_class,
                    confidence: result.classification.confidence,
                });
            }
            if (result.cls_gradcam_url) {
                console.log('Classification Grad-CAM URL:', result.cls_gradcam_url);
            }
            console.log('Original image URL:', result.original_url);
            console.groupEnd();

            // USE THE REAL BACKEND DATA DIRECTLY - DO NOT MODIFY OR REPLACE
            this.analysisResult = result;

            if (result && result.segmentation) {
                // Reset overlay controls whenever new segmentation data is loaded.
                this.segViewMode = 'overlay';
                this.segOpacity = 0.6;
            }
            this.step = 'results';
        } catch (err) {
            this.error = err.message;
            this.step = 'intent';
        }
    },

    /**
     * Re-run missing analysis (if user chose classification only, run segmentation)
     */
    async runMissingAnalysis(missingIntent) {
        this.loading = true;
        this.error = null;

        try {
            const result = await API.runInference(this.imageId, missingIntent, this.imageUrl);

            // LOG THE BACKEND RESPONSE
            console.group(`📊 MISSING ANALYSIS RESULT (${missingIntent})`);
            console.log('Result:', result);
            console.groupEnd();

            // USE REAL BACKEND DATA DIRECTLY
            if (missingIntent === 'classification' && result.classification) {
                this.analysisResult.classification = result.classification;
                this.analysisResult.cls_gradcam_url = result.cls_gradcam_url;
            }
            if (missingIntent === 'segmentation' && result.segmentation) {
                this.analysisResult.segmentation = result.segmentation;
                this.segViewMode = 'overlay';
                this.segOpacity = 0.6;
            }
        } catch (err) {
            this.error = err.message;
        } finally {
            this.loading = false;
        }
    },

    /**
     * Send chat message
     */
    async sendChatMessage() {
        const message = this.chatInput.trim();
        if (!message) return;

        this.error = null;
        this.loading = true;
        this.chatInput = '';

        // Add user message with reassignment for Alpine reactivity
        this.chatHistory = [...this.chatHistory, { role: 'user', content: message }];
        console.log('✅ User message added to history. Total messages:', this.chatHistory.length);

        try {
            // Build system prompt with analysis context
            let systemPrompt = GroqService.systemPrompts.chat;
            if (this.analysisResult && this.analysisResult.classification) {
                const cls = this.analysisResult.classification;
                const seg = this.analysisResult.segmentation || {};
                systemPrompt += `\n\nAnalysis Context:\n- Tumor Type: ${cls.top_class || 'Unknown'}\n- Confidence: ${((cls.confidence || 0) * 100).toFixed(1)}%\n- Malignancy: ${cls.malignancy || 'Unknown'}\n- Tumor Coverage: ${(seg.tumor_coverage || 0).toFixed(1)}%`;
            }

            // Build message array - INCLUDE all messages including the current user message
            const messages = [
                { role: 'system', content: systemPrompt },
                ...this.chatHistory
            ];

            console.log('🔍 Message Array Debug:');
            console.log('  - Total messages to send:', messages.length);
            messages.forEach((msg, idx) => {
                const content = msg.content.substring(0, 60).replace(/\n/g, ' ');
                console.log(`    [${idx}] ${msg.role}: ${content}...`);
            });
            console.log('  - API Key available:', !!CONFIG.GROQ_API_KEY);
            console.log('  - API Key starts with:', CONFIG.GROQ_API_KEY ? CONFIG.GROQ_API_KEY.substring(0, 10) : 'N/A');

            // Call Groq directly
            const reply = await GroqService.call(messages, 0.7);

            console.log('📥 Received reply from Groq. Length:', reply.length);
            console.log('📥 Reply content:', reply.substring(0, 100) + '...');

            // Add assistant message with reassignment for Alpine reactivity
            this.chatHistory = [...this.chatHistory, { role: 'assistant', content: reply }];
            console.log('✅ Assistant message added. Total messages now:', this.chatHistory.length);

            // Use Alpine's $nextTick for guaranteed DOM update before scroll
            this.$nextTick(() => {
                const chatContainer = this.$refs?.chatMessages;
                if (chatContainer) {
                    chatContainer.scrollTop = chatContainer.scrollHeight;
                    console.log('📍 Chat scrolled to bottom');
                }
            });
        } catch (err) {
            console.error('🚨 CHAT ERROR:', err);
            console.error('  - Error message:', err.message);
            console.error('  - Error stack:', err.stack);
            this.error = '❌ Chat Error: ' + err.message;
            // Remove the user message since send failed
            this.chatHistory = this.chatHistory.slice(0, -1);
        } finally {
            this.loading = false;
        }
    },

    /**
     * Generate report
     */
    async generateReport() {
        this.error = null;
        this.loading = true;

        try {
            console.log('🔄 Starting report generation...');
            console.log('  - Analysis result:', this.analysisResult ? 'Yes' : 'No');
            console.log('  - Chat history:', this.chatHistory.length, 'messages');
            console.log('  - Patient info:', this.patientInfo);

            // Build comprehensive analysis data for report
            const cls = (this.analysisResult?.classification) || {};
            const seg = (this.analysisResult?.segmentation) || {};

            const analysisData = `\nAI ANALYSIS RESULTS:
- Primary Classification: ${cls.top_class || 'Not performed yet'}
- Classification Confidence: ${cls.confidence ? ((cls.confidence || 0) * 100).toFixed(1) + '%' : 'N/A'}
- Malignancy Assessment: ${cls.malignancy || 'Not available'}
- Tumor Segmentation Coverage: ${seg.tumor_coverage ? (seg.tumor_coverage || 0).toFixed(1) + '%' : 'Not available'}`;

            // Build patient context
            const patientContext = `\nPATIENT INFORMATION:
- Case ID: ${this.patientInfo.caseId || 'Not provided'}
- Name: ${this.patientInfo.name || 'Not provided'}
- Age: ${this.patientInfo.age || 'Not provided'}
- Clinical Indication: ${this.patientInfo.indication || 'AI-assisted bone tumor analysis'}`;

            // Extract clinical notes from chat history
            let chatContext = '';
            if (this.chatHistory && this.chatHistory.length > 0) {
                const userMessages = this.chatHistory
                    .filter(msg => msg.role === 'user')
                    .map(msg => msg.content)
                    .join(' | ');

                if (userMessages) {
                    chatContext = `\nCLINICAL DISCUSSION NOTES:\n${userMessages.substring(0, 500)}`;
                }
            }

            // Build system prompt with all context
            const systemPrompt = GroqService.systemPrompts.report + analysisData + patientContext + chatContext;

            console.log('📤 Sending to Groq API...');
            console.log('  - System prompt length:', systemPrompt.length);

            // Call Groq directly (frontend to Groq API)
            const messages = [
                { role: 'system', content: systemPrompt },
                { role: 'user', content: 'Generate a professional radiology report using the exact structure and all information provided in the system prompt. Ensure the report is clinically appropriate, concise, and fits on one page.' }
            ];

            const reportText = await GroqService.call(messages, 0.3);

            console.log('✅ Report generated successfully! Length:', reportText.length);

            this.report = reportText;
            this.pdfUrl = null;
            this.showPatientModal = false;
            this.step = 'report';

            // Ensure DOM updates and scroll to report
            this.$nextTick(() => {
                const reportSection = document.querySelector('[x-show="step === \'report\'"]');
                if (reportSection) {
                    console.log('📍 Scrolling to report section');
                    reportSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
            });
        } catch (err) {
            this.error = err.message || 'Failed to generate report. Please try again.';
            console.error('❌ Report generation error:', err);
            console.error('Stack:', err.stack);
        } finally {
            this.loading = false;
        }
    },

    /**
     * Reset to landing
     */
    resetAll() {
        this.step = 'landing';
        this.imageId = null;
        this.imageUrl = null;
        this.fileName = null;
        this.intent = 'full';
        this.analysisResult = null;
        this.chatHistory = [];
        this.chatInput = '';
        this.report = null;
        this.pdfUrl = null;
        this.segViewMode = 'overlay';
        this.segOpacity = 0.6;
        this.error = null;
        this.loading = false;
        this.showPatientModal = false;
        this.patientInfo = { caseId: '', name: '', age: '', indication: '' };
    },

    // ========================================================================
    // RENDERING UTILITIES
    // ========================================================================

    /**
     * Format confidence as percentage
     */
    formatConfidence(value) {
        return (value * 100).toFixed(1);
    },

    /**
     * Format coverage as percentage
     */
    formatCoverage(value) {
        return value.toFixed(1);
    },

    /**
     * Build color/width style for tumor coverage bar.
     * 0-20: blue, 20-40: green, 40-60: orange, 60-100: red.
     */
    getTumorCoverageFillStyle(value) {
        const clamped = clampNumber(value, 0, 100);

        let gradient = 'linear-gradient(90deg, #3b82f6 0%, #2563eb 100%)';
        if (clamped >= 60) {
            gradient = 'linear-gradient(90deg, #ef4444 0%, #dc2626 100%)';
        } else if (clamped >= 40) {
            gradient = 'linear-gradient(90deg, #f97316 0%, #ea580c 100%)';
        } else if (clamped >= 20) {
            gradient = 'linear-gradient(90deg, #22c55e 0%, #16a34a 100%)';
        }

        return `width: ${clamped}%; background: ${gradient};`;
    },

    getSegOverlaySrc(segmentation) {
        if (!segmentation) return '';
        return API.fileUrl(segmentation.overlay_url || segmentation.mask_url || segmentation.gradcam_url || '');
    },

    getSegMaskSrc(segmentation) {
        if (!segmentation) return '';
        return API.fileUrl(segmentation.mask_url || segmentation.overlay_url || '');
    },

    getSegGradcamSrc(segmentation) {
        if (!segmentation) return '';
        return API.fileUrl(segmentation.gradcam_url || segmentation.overlay_url || '');
    },

    getConfidenceFillStyle(value) {
        const ratio = clampNumber(value, 0, 1);
        return `width: ${ratio * 100}%; background: linear-gradient(90deg, #3b82f6 0%, #2563eb 100%);`;
    },

    /**
     * Keep overlay opacity bounded and reactive.
     */
    getOverlayStyle(opacity) {
        const clamped = clampNumber(opacity, 0, 1);
        return `opacity: ${clamped};`;
    },

    /**
     * Get malignancy badge color
     */
    getMalignancyColor(malignancy) {
        if (!malignancy) return 'bg-gray-100 text-gray-600 border-gray-200';
        if (malignancy.toLowerCase().includes('malignant')) {
            return 'bg-red-100 text-red-700 border-red-200';
        }
        if (malignancy.toLowerCase().includes('benign')) {
            if (malignancy.toLowerCase().includes('locally')) {
                return 'bg-amber-100 text-amber-700 border-amber-200';
            }
            return 'bg-green-100 text-green-700 border-green-200';
        }
        return 'bg-gray-100 text-gray-600 border-gray-200';
    },

    /**
     * Simple markdown to HTML converter
     * Converts: **bold**, *italic*, - list, 1. numbered, # heading, [link](url)
     */
    markdownToHtml(text) {
        if (!text) return '';

        let html = text;

        // Headers
        html = html.replace(/^### (.*?)$/gm, '<div class="text-sm font-bold text-slate-200 mt-4 mb-2">$1</div>');
        html = html.replace(/^## (.*?)$/gm, '<div class="text-base font-bold text-slate-100 mt-4 mb-2">$1</div>');
        html = html.replace(/^# (.*?)$/gm, '<div class="text-lg font-bold text-white mt-2 mb-2">$1</div>');

        // Bold
        html = html.replace(/\*\*(.*?)\*\*/g, '<strong class="font-semibold text-white">$1</strong>');

        // Italic
        html = html.replace(/\*(.*?)\*/g, '<em class="italic">$1</em>');

        // Links
        html = html.replace(/\[(.*?)\]\((.*?)\)/g, '<a href="$2" class="text-blue-400 underline hover:text-blue-300" target="_blank">$1</a>');

        // Numbered lists
        html = html.replace(/^\d+\.\s+(.*?)$/gm, '<div class="flex gap-3 ml-2 py-1"><span class="text-blue-400 font-semibold min-w-[20px]">•</span><span>$1</span></div>');

        // Bullet lists
        html = html.replace(/^[-*]\s+(.*?)$/gm, '<div class="flex gap-3 ml-2 py-1"><span class="text-blue-400">•</span><span>$1</span></div>');

        // Line breaks
        html = html.replace(/\n\n/g, '</p><p class="py-1">');
        html = html.replace(/\n/g, '<br>');

        return `<p class="text-sm text-slate-300 leading-relaxed py-1">${html}</p>`;
    },

    /**
     * Render markdown table
     */
    renderMarkdownTable(text) {
        const tableMatch = text.match(/^\|(.+)\|\n\|[-:\| ]+\|\n((?:\|.+\|\n?)*)/m);
        if (!tableMatch) return null;

        const headerRow = tableMatch[1].split('|').map(c => c.trim()).filter(c => c);
        const bodyLines = tableMatch[2].trim().split('\n');
        const bodyRows = bodyLines.map(line =>
            line.split('|').map(c => c.trim()).filter(c => c)
        );

        let html = '<table class="w-full text-sm border-collapse my-2"><thead><tr class="bg-slate-700">';
        headerRow.forEach(cell => {
            html += `<th class="px-3 py-2 text-left text-xs font-semibold text-white border border-slate-600">${cell}</th>`;
        });
        html += '</tr></thead><tbody>';

        bodyRows.forEach((row, idx) => {
            const bgClass = idx % 2 === 0 ? 'bg-slate-800' : 'bg-slate-900';
            html += `<tr class="${bgClass}">`;
            row.forEach(cell => {
                html += `<td class="px-3 py-2 text-slate-300 border border-slate-700">${cell}</td>`;
            });
            html += '</tr>';
        });

        html += '</tbody></table>';
        return html;
    },
};

// ============================================================================
// ALPINE.JS INITIALIZATION
// ============================================================================

// Create Alpine component function that returns component with ALL state directly (no spreading, no appState)
function createAppComponent() {
    console.log('🚀 createAppComponent() called - Alpine.js is initializing');

    return {
        // ===== ALL STATE DIRECTLY HERE - NO appState OBJECT =====

        // Navigation
        step: 'landing',

        // Upload state
        imageId: null,
        imageUrl: null,
        fileName: null,

        // Inference
        intent: 'full',
        analysisResult: null,

        // Chat
        chatHistory: [],
        chatInput: '',

        // Report
        report: null,
        pdfUrl: null,
        showPatientModal: false,
        patientInfo: { caseId: '', name: '', age: '', indication: '' },

        // UI state
        loading: false,
        error: null,

        // Classification viewer
        clsViewMode: 'hidden',

        // Segmentation viewer
        segViewMode: 'overlay',
        segOpacity: 0.6,

        showStreamingChatError: false,

        // ===== ALL METHODS DIRECTLY HERE - uses this.PROPERTY directly =====

        // Expose API utilities
        API,
        apiFileUrl(path) {
            return API.fileUrl(path);
        },
        clampNumber,

        // Event handlers - bind to App methods
        async handleFileUpload(file) {
            console.log('📁 handleFileUpload triggered');
            return await App.handleFileUpload.call(this, file);
        },
        async selectIntent(intent) {
            console.log('🎯 selectIntent triggered:', intent);
            return await App.selectIntent.call(this, intent);
        },
        async runMissingAnalysis(missingIntent) {
            console.log('🔄 runMissingAnalysis triggered:', missingIntent);
            return await App.runMissingAnalysis.call(this, missingIntent);
        },
        async sendChatMessage() {
            console.log('💬 sendChatMessage triggered');
            return await App.sendChatMessage.call(this);
        },
        async generateReport() {
            console.log('📄 generateReport triggered');
            return await App.generateReport.call(this);
        },
        resetAll() {
            console.log('🔄 resetAll triggered');
            return App.resetAll.call(this);
        },

        // Rendering utilities
        formatConfidence: App.formatConfidence.bind(App),
        formatCoverage: App.formatCoverage.bind(App),
        getConfidenceFillStyle: App.getConfidenceFillStyle.bind(App),
        getTumorCoverageFillStyle: App.getTumorCoverageFillStyle.bind(App),
        getSegOverlaySrc: App.getSegOverlaySrc.bind(App),
        getSegMaskSrc: App.getSegMaskSrc.bind(App),
        getSegGradcamSrc: App.getSegGradcamSrc.bind(App),
        getOverlayStyle: App.getOverlayStyle.bind(App),
        getMalignancyColor: App.getMalignancyColor.bind(App),
        markdownToHtml: App.markdownToHtml.bind(App),
        renderMarkdownTable: App.renderMarkdownTable.bind(App),

        // Helper method to open report modal
        openReportModal() {
            console.log('🎯 openReportModal clicked - opening patient info modal');
            console.log('   Before:', 'showPatientModal =', this.showPatientModal);

            this.showPatientModal = true;

            console.log('   After:', 'showPatientModal =', this.showPatientModal);
            console.log('   ✅ State updated - Alpine should detect change');

            // Force Alpine to re-evaluate
            if (window.Alpine && window.Alpine.version) {
                console.log('   📍 Triggering Alpine reactivity...');
            }
        },
    };
}

// ============================================================================
// VANILLA JS FALLBACK - Report generation without Alpine
// ============================================================================

window.generateReportVanilla = async () => {
    console.log('📄 generateReportVanilla() called - Vanilla JS report generation');

    // Get form values
    const caseId = document.getElementById('caseId')?.value || '';
    const patientName = document.getElementById('patientName')?.value || '';
    const patientAge = document.getElementById('patientAge')?.value || '';
    const clinicalIndication = document.getElementById('clinicalIndication')?.value || '';

    console.log('📋 Patient Info:', { caseId, patientName, patientAge, clinicalIndication });

    // Build patient context for Groq
    const patientContext = `\nPATIENT INFORMATION:
- Case ID: ${caseId || 'Not provided'}
- Name: ${patientName || 'Not provided'}
- Age: ${patientAge || 'Not provided'}
- Clinical Indication: ${clinicalIndication || 'AI-assisted bone tumor analysis'}`;

    // Build system prompt
    const systemPrompt = GroqService.systemPrompts.report + patientContext;

    console.log('📤 Calling Groq API to generate report...');

    try {
        const messages = [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: 'Generate a professional radiology report using the exact structure and all information provided in the system prompt. Ensure the report is clinically appropriate, concise, and fits on one page.' }
        ];

        const reportText = await GroqService.call(messages, 0.3);

        console.log('✅ Report generated! Length:', reportText.length);

        // Display the report
        const reportDisplay = document.getElementById('report-display');
        if (reportDisplay) {
            reportDisplay.innerHTML = `<div class="prose prose-invert max-w-none text-sm"><pre style="white-space: pre-wrap; word-wrap: break-word; font-family: 'Courier New', monospace; background: #1e293b; padding: 1.5rem; border-radius: 0.5rem; border: 1px solid #334155;">${reportText}</pre></div>`;
            reportDisplay.style.display = 'block';
        }

        // Hide modal
        window.toggleModal(false);

        // Scroll to report
        setTimeout(() => {
            reportDisplay?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 100);

    } catch (err) {
        console.error('❌ Report generation error:', err);
        alert('Error generating report: ' + err.message);
    }
};

// Make App and createAppComponent globally available
window.App = App;
window.createAppComponent = createAppComponent;
console.log('✅ [3/3] app.js loaded successfully');
console.log('   window.App object available');
console.log('   window.createAppComponent() function available');
console.log('');
console.log('🚀 All scripts loaded! Waiting for Alpine.js to initialize...');

// Initialize when DOM is ready
document.addEventListener('DOMContentLoaded', async () => {
    console.log('📍 DOMContentLoaded fired');

    // Check if backend is reachable (with 2 second timeout)
    try {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 2000);

        const response = await fetch(`${API.base}/health`, { signal: controller.signal });
        clearTimeout(timeoutId);

        if (response.ok) {
            console.log('✓ Backend is reachable at', API.base);
        }
    } catch (err) {
        // Backend not reachable - enable demo mode
        console.warn('⚠️ Backend not reachable at', API.base, '- enabling DEMO MODE');
        API.DEMO_MODE = true;
        console.log('💡 To use real backend, start it with:');
        console.log('   cd btxrd-backend');
        console.log('   python -m uvicorn app.main:app --host 0.0.0.0 --port 8000');
    }

    // Initialize Groq API key
    try {
        console.log('🔄 Loading Groq API configuration...');

        // First, try to load from backend if available
        if (!API.DEMO_MODE) {
            try {
                await CONFIG.loadGroqKey();
                console.log('✅ Groq API key loaded from backend');
            } catch (backendErr) {
                console.warn('⚠️ Could not load Groq key from backend, using fallback...');
                // Backend failed to provide key - that's OK, use the direct key
            }
        }

        // Check if we have a key (from backend or hardcoded)
        if (CONFIG.GROQ_API_KEY && CONFIG.GROQ_API_KEY !== 'your_groq_api_key_here') {
            console.log('✅ Groq service ready for chat and report generation');
            console.log('   Key loaded from:', !API.DEMO_MODE ? 'backend' : 'frontend config');
        } else {
            console.error('❌ Groq API key is missing!');
            console.error('Fix: Add GROQ_API_KEY to .env file in btxrd-backend directory');
        }
    } catch (err) {
        // Non-fatal error - app still works, just can't use Groq
        console.warn('⚠️ Groq initialization warning:', err.message);
    }

    App.init();
    console.log('✅ App initialization complete');
});

// Alpine will auto-initialize when it loads (defer in HTML)
