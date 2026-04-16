/**
 * API Configuration
 * Edit API_BASE_URL to match your Jetson IP and port
 * Examples:
 *   - Local: http://localhost:8000
 *   - Jetson (LAN): http://192.168.1.50:8000
 *   - Jetson (mDNS): http://jetson-nano.local:8000
 */

console.log('📍 [1/3] config.js loading...');

const CONFIG = {
    // API Base URL - change this for your deployment
    API_BASE_URL: (() => {
        // 1. Check if served from same origin (backend serving frontend)
        if (typeof window !== 'undefined' && window.location.hostname) {
            const protocol = window.location.protocol;
            const hostname = window.location.hostname;

            // If on port 8000, use same protocol/host
            if (window.location.port === '8000') {
                return `${protocol}//${hostname}:8000`;
            }

            // If on port 3000, assume backend on 8000 same host
            if (window.location.port === '3000' || !window.location.port) {
                return `${protocol}//${hostname}:8000`;
            }
        }

        // Fallback
        return 'http://localhost:8000';
    })(),

    // Groq API Configuration
    // Set via environment variable or backend endpoint
    GROQ_API_KEY: process.env.GROQ_API_KEY || '', // Set in .env file (fallback if backend down)
    GROQ_CONFIG_ENDPOINT: '/api/groq-config', // Endpoint to fetch API key from server

    // Upload settings
    MAX_FILE_SIZE_MB: 20,
    ALLOWED_MIME_TYPES: ['image/png', 'image/jpeg', 'image/jpg', 'image/webp'],

    // UI settings
    ANIMATION_DURATION: 300,

    /**
     * Load Groq API key from backend or environment
     */
    async loadGroqKey() {
        // If we already have a key, don't override it
        if (this.GROQ_API_KEY && this.GROQ_API_KEY !== 'your_groq_api_key_here') {
            console.log('✅ Using Groq API key from config');
            return this.GROQ_API_KEY;
        }

        // Try to get from backend endpoint
        try {
            console.log('📡 Attempting to fetch Groq API key from', this.GROQ_CONFIG_ENDPOINT);
            const response = await fetch(this.GROQ_CONFIG_ENDPOINT, {
                headers: { 'Content-Type': 'application/json' }
            });

            if (!response.ok) {
                throw new Error(`Backend returned ${response.status}`);
            }

            const data = await response.json();
            const apiKey = data.api_key || data.apiKey;

            if (!apiKey || apiKey.trim() === '') {
                console.warn('⚠️ Backend returned empty API key, using fallback');
                return this.GROQ_API_KEY;
            }

            this.GROQ_API_KEY = apiKey;
            console.log('✅ Groq API key loaded from backend. Key starts with:', apiKey.substring(0, 10));
            return apiKey;
        } catch (e) {
            console.warn('⚠️ Could not load from backend:', e.message);
            console.log('✅ Using fallback Groq API key from frontend config');
            // Fallback to the direct key in config
            return this.GROQ_API_KEY;
        }
    }
};

// Export for modules
if (typeof module !== 'undefined' && module.exports) {
    module.exports = CONFIG;
}

console.log('✅ [1/3] config.js loaded successfully');
