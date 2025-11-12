
import React, { useState, useRef, useCallback } from 'react';
import { GoogleGenAI, LiveSession, LiveServerMessage, Modality, Blob } from '@google/genai';
import { MicrophoneIcon, StopIcon, PulseIcon } from './components/Icons';
import { decode, decodeAudioData, encode } from './utils/audio';

type ConversationTurn = {
  speaker: 'user' | 'model';
  text: string;
};

const App: React.FC = () => {
  const [isConnecting, setIsConnecting] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [conversationHistory, setConversationHistory] = useState<ConversationTurn[]>([]);
  const [currentUserTranscript, setCurrentUserTranscript] = useState('');
  const [currentModelTranscript, setCurrentModelTranscript] = useState('');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  
  const sessionPromiseRef = useRef<Promise<LiveSession> | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inputAudioContextRef = useRef<AudioContext | null>(null);
  const outputAudioContextRef = useRef<AudioContext | null>(null);
  const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);

  const accumulatedInput = useRef('');
  const accumulatedOutput = useRef('');
  const nextStartTime = useRef(0);
  const audioSources = useRef<Set<AudioBufferSourceNode>>(new Set());

  const cleanup = useCallback(() => {
    isRecording && setIsRecording(false);
    isConnecting && setIsConnecting(false);

    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    
    if (scriptProcessorRef.current) {
        scriptProcessorRef.current.disconnect();
        scriptProcessorRef.current = null;
    }

    inputAudioContextRef.current?.close().catch(console.error);
    inputAudioContextRef.current = null;

    outputAudioContextRef.current?.close().catch(console.error);
    outputAudioContextRef.current = null;
    
    sessionPromiseRef.current?.then(session => session.close()).catch(console.error);
    sessionPromiseRef.current = null;
    
    audioSources.current.forEach(source => source.stop());
    audioSources.current.clear();
    nextStartTime.current = 0;
  }, [isRecording, isConnecting]);

  const handleStartConversation = useCallback(async () => {
    setErrorMessage(null);
    setIsConnecting(true);
    setConversationHistory([]);
    setCurrentUserTranscript('');
    setCurrentModelTranscript('');

    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        streamRef.current = stream;

        // FIX: Cast window to `any` to support `webkitAudioContext` for older browsers without TypeScript errors.
        inputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 16000 });
        // FIX: Cast window to `any` to support `webkitAudioContext` for older browsers without TypeScript errors.
        outputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });
        
        const ai = new GoogleGenAI({ apiKey: process.env.API_KEY as string });

        sessionPromiseRef.current = ai.live.connect({
            model: 'gemini-2.5-flash-native-audio-preview-09-2025',
            config: {
                responseModalities: [Modality.AUDIO],
                inputAudioTranscription: {},
                outputAudioTranscription: {},
                speechConfig: {
                    voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Zephyr' } },
                },
            },
            callbacks: {
                onopen: () => {
                    setIsConnecting(false);
                    setIsRecording(true);
                    const source = inputAudioContextRef.current!.createMediaStreamSource(stream);
                    const scriptProcessor = inputAudioContextRef.current!.createScriptProcessor(4096, 1, 1);
                    scriptProcessorRef.current = scriptProcessor;

                    scriptProcessor.onaudioprocess = (audioProcessingEvent) => {
                        const inputData = audioProcessingEvent.inputBuffer.getChannelData(0);
                        // FIX: Converted audio data to a PCM blob more efficiently, following Gemini API guidelines.
                        // This avoids creating an intermediate array via `.map()` in a performance-critical audio processing callback.
                        const l = inputData.length;
                        const int16 = new Int16Array(l);
                        for (let i = 0; i < l; i++) {
                            int16[i] = inputData[i] * 32768;
                        }
                        const pcmBlob: Blob = {
                            data: encode(new Uint8Array(int16.buffer)),
                            mimeType: 'audio/pcm;rate=16000',
                        };
                        sessionPromiseRef.current?.then((session) => {
                            session.sendRealtimeInput({ media: pcmBlob });
                        });
                    };
                    source.connect(scriptProcessor);
                    scriptProcessor.connect(inputAudioContextRef.current!.destination);
                },
                onmessage: async (message: LiveServerMessage) => {
                    if (message.serverContent?.inputTranscription) {
                        const text = message.serverContent.inputTranscription.text;
                        accumulatedInput.current += text;
                        setCurrentUserTranscript(accumulatedInput.current);
                    }
                    if (message.serverContent?.outputTranscription) {
                        const text = message.serverContent.outputTranscription.text;
                        accumulatedOutput.current += text;
                        setCurrentModelTranscript(accumulatedOutput.current);
                    }
                    if (message.serverContent?.turnComplete) {
                        const fullInput = accumulatedInput.current;
                        const fullOutput = accumulatedOutput.current;
                        
                        setConversationHistory(prev => [
                            ...prev,
                            { speaker: 'user', text: fullInput },
                            { speaker: 'model', text: fullOutput }
                        ]);

                        accumulatedInput.current = '';
                        accumulatedOutput.current = '';
                        setCurrentUserTranscript('');
                        setCurrentModelTranscript('');
                    }

                    const audioData = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
                    if (audioData) {
                        const outputAudioContext = outputAudioContextRef.current!;
                        nextStartTime.current = Math.max(nextStartTime.current, outputAudioContext.currentTime);

                        const audioBuffer = await decodeAudioData(decode(audioData), outputAudioContext, 24000, 1);
                        const source = outputAudioContext.createBufferSource();
                        source.buffer = audioBuffer;
                        source.connect(outputAudioContext.destination);

                        source.addEventListener('ended', () => {
                            audioSources.current.delete(source);
                        });

                        source.start(nextStartTime.current);
                        nextStartTime.current += audioBuffer.duration;
                        audioSources.current.add(source);
                    }

                    if (message.serverContent?.interrupted) {
                         audioSources.current.forEach(source => source.stop());
                         audioSources.current.clear();
                         nextStartTime.current = 0;
                    }
                },
                onerror: (e: ErrorEvent) => {
                    console.error('Session error:', e);
                    let detailedErrorMessage = `A session error occurred: ${e.message}. Please try again.`;
                    // Provide a more specific error message for common network-related issues.
                    if (e.message && e.message.toLowerCase().includes('network error')) {
                        detailedErrorMessage = 'A network error occurred. This could be due to an intermittent connection issue or an improperly configured API key. Please check your network and ensure your API key is correctly set up, then refresh the page and try again.';
                    }
                    setErrorMessage(detailedErrorMessage);
                    cleanup();
                },
                onclose: () => {
                    console.log('Session closed.');
                    cleanup();
                },
            },
        });

    } catch (error) {
        console.error('Failed to start conversation:', error);
        if (error instanceof Error && (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError')) {
            setErrorMessage('Microphone permission was denied. Please enable microphone access in your browser\'s site settings and try again.');
        } else {
            setErrorMessage('An unexpected error occurred while accessing the microphone. Please ensure it is connected and working correctly.');
        }
        cleanup();
    }
  }, [cleanup]);
  

  const handleStopConversation = useCallback(() => {
    cleanup();
  }, [cleanup]);

  const renderTurn = (turn: ConversationTurn, index: number) => (
    <div key={index} className={`flex flex-col mb-4 ${turn.speaker === 'user' ? 'items-end' : 'items-start'}`}>
        <div className={`rounded-2xl p-3 max-w-lg ${turn.speaker === 'user' ? 'bg-gem-brand text-gem-onyx rounded-br-none' : 'bg-gem-stone text-gem-mist rounded-bl-none'}`}>
            <p className="text-sm font-medium mb-1 capitalize">{turn.speaker}</p>
            <p>{turn.text}</p>
        </div>
    </div>
  );

  return (
    <div className="flex flex-col h-screen bg-gem-charcoal font-sans">
        <header className="p-4 border-b border-gem-stone">
            <h1 className="text-xl font-bold text-center text-gem-mist">Conversational Voice App</h1>
        </header>

        <main className="flex-1 overflow-y-auto p-4 md:p-6">
            <div className="max-w-3xl mx-auto">
                {errorMessage && (
                    <div className="text-center text-red-400 mt-20 bg-red-900/30 p-6 rounded-lg border border-red-500/50">
                        <h2 className="text-2xl font-semibold mb-3">Error</h2>
                        <p>{errorMessage}</p>
                    </div>
                )}
                {conversationHistory.length === 0 && !isRecording && !isConnecting && !errorMessage && (
                    <div className="text-center text-gem-slate mt-20">
                        <h2 className="text-2xl font-semibold mb-2">Welcome!</h2>
                        <p>Click the microphone button to start a conversation.</p>
                    </div>
                )}
                {conversationHistory.map(renderTurn)}
                {currentUserTranscript && (
                     <div className="flex flex-col mb-4 items-end">
                        <div className="rounded-2xl p-3 max-w-lg bg-gem-brand/70 text-gem-onyx rounded-br-none opacity-75">
                            <p className="text-sm font-medium mb-1 capitalize">User</p>
                            <p>{currentUserTranscript}</p>
                        </div>
                    </div>
                )}
                 {currentModelTranscript && (
                     <div className="flex flex-col mb-4 items-start">
                        <div className="rounded-2xl p-3 max-w-lg bg-gem-stone/70 text-gem-mist rounded-bl-none opacity-75">
                            <p className="text-sm font-medium mb-1 capitalize">Model</p>
                            <p>{currentModelTranscript}</p>
                        </div>
                    </div>
                )}
            </div>
        </main>
        
        <footer className="bg-gem-charcoal p-4 border-t border-gem-stone flex justify-center items-center">
            {!isRecording && !isConnecting && (
                <button
                    onClick={handleStartConversation}
                    className="bg-gem-brand text-gem-onyx rounded-full p-4 hover:bg-opacity-90 transition-all duration-200 shadow-lg focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-gem-charcoal focus:ring-gem-brand"
                    aria-label="Start Conversation"
                >
                    <MicrophoneIcon />
                </button>
            )}
            {isConnecting && (
                <div className="flex items-center space-x-3 text-gem-slate">
                    <PulseIcon />
                    <span>Connecting...</span>
                </div>
            )}
            {isRecording && (
                 <button
                    onClick={handleStopConversation}
                    className="bg-red-600 text-white rounded-full p-4 hover:bg-red-700 transition-all duration-200 shadow-lg animate-pulse-slow ring-4 ring-red-600/50 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-gem-charcoal focus:ring-red-500"
                    aria-label="Stop Conversation"
                >
                    <StopIcon />
                </button>
            )}
        </footer>
    </div>
  );
};

export default App;
