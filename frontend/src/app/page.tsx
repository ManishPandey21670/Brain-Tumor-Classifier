"use client";

import { useState, useRef } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { UploadCloud, CheckCircle2, AlertCircle, Loader2, BrainCircuit } from "lucide-react";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [previewURL, setPreviewURL] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<string | null>(null);
  const [confidence, setConfidence] = useState<number | null>(null);
  const [allProbs, setAllProbs] = useState<Record<string, number> | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile && droppedFile.type.startsWith("image/")) {
      setFile(droppedFile);
      setPreviewURL(URL.createObjectURL(droppedFile));
      setPrediction(null);
      setConfidence(null);
      setAllProbs(null);
      setError(null);
    }
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    if (selectedFile) {
      setFile(selectedFile);
      setPreviewURL(URL.createObjectURL(selectedFile));
      setPrediction(null);
      setConfidence(null);
      setAllProbs(null);
      setError(null);
    }
  };

  const handlePredict = async () => {
    if (!file) return;

    setLoading(true);
    setPrediction(null);
    setError(null);

    const formData = new FormData();
    formData.append("image", file);

    try {
      // POST to the local Flask backend
      const response = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Server returned ${response.status}`);
      }

      const data = await response.json();
      if (data.error) {
        throw new Error(data.error);
      }
      setPrediction(data.prediction);
      setConfidence(data.confidence);
      setAllProbs(data.all_probabilities);
    } catch (err: any) {
      setError(err.message || "Failed to communicate with the server.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100 flex items-center justify-center p-4 selection:bg-indigo-500/30">
      {/* Dynamic Background Gradients */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none">
        <div className="absolute -top-[20%] -left-[10%] w-[50%] h-[50%] bg-indigo-600/20 blur-[120px] rounded-full mix-blend-screen" />
        <div className="absolute top-[60%] -right-[10%] w-[40%] h-[60%] bg-violet-600/20 blur-[120px] rounded-full mix-blend-screen" />
      </div>

      <motion.main 
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, ease: "easeOut" }}
        className="relative z-10 w-full max-w-2xl"
      >
        <div className="backdrop-blur-xl bg-neutral-900/60 border border-neutral-800 p-8 md:p-12 rounded-3xl shadow-2xl">
          
          <div className="text-center mb-10">
            <motion.div
              initial={{ scale: 0 }}
              animate={{ scale: 1 }}
              transition={{ delay: 0.2, type: "spring" }}
              className="mx-auto w-16 h-16 bg-gradient-to-br from-indigo-500 to-violet-500 rounded-2xl flex items-center justify-center mb-6 shadow-lg shadow-indigo-500/25"
            >
              <BrainCircuit className="w-8 h-8 text-white" />
            </motion.div>
            <h1 className="text-4xl md:text-5xl font-bold tracking-tight bg-gradient-to-br from-white to-neutral-400 bg-clip-text text-transparent mb-3">
              Brain Tumor Classifier
            </h1>
            <p className="text-neutral-400 text-lg">
              Upload an MRI scan to securely predict tumor types using our advanced MobileNetV2 neural network.
            </p>
          </div>

          <div 
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleFileDrop}
            onClick={() => !file && fileInputRef.current?.click()}
            className={`
              relative group flex flex-col items-center justify-center w-full h-64 border-2 border-dashed rounded-2xl transition-all duration-300
              ${file 
                ? "border-neutral-700 bg-neutral-800/30" 
                : "border-neutral-700 hover:border-indigo-500 hover:bg-indigo-500/5 cursor-pointer"}
            `}
          >
            <input 
              type="file" 
              accept="image/*" 
              className="hidden" 
              ref={fileInputRef} 
              onChange={handleFileSelect}
            />

            <AnimatePresence mode="wait">
              {!file ? (
                <motion.div 
                  key="upload"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="flex flex-col items-center text-center p-6"
                >
                  <div className="w-16 h-16 mb-4 rounded-full bg-neutral-800 flex items-center justify-center group-hover:bg-indigo-500/10 group-hover:text-indigo-400 transition-colors">
                    <UploadCloud className="w-8 h-8 text-neutral-400 group-hover:text-indigo-400" />
                  </div>
                  <p className="text-lg font-medium text-neutral-200">Drag & drop your MRI scan</p>
                  <p className="text-sm text-neutral-500 mt-2">or click to browse from your computer</p>
                </motion.div>
              ) : (
                <motion.div 
                  key="preview"
                  initial={{ opacity: 0, scale: 0.95 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0 }}
                  className="w-full h-full relative"
                >
                  <img 
                    src={previewURL!} 
                    alt="MRI Preview" 
                    className="w-full h-full object-contain rounded-xl p-2"
                  />
                  <button 
                    onClick={(e) => {
                      e.stopPropagation();
                      setFile(null);
                      setPreviewURL(null);
                      setPrediction(null);
                    }}
                    className="absolute top-4 right-4 bg-black/60 hover:bg-red-500/80 backdrop-blur-md text-white p-2 rounded-full transition-colors"
                  >
                    ✕
                  </button>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          <AnimatePresence>
            {file && (
              <motion.div 
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                className="mt-8 flex flex-col items-center"
              >
                <button
                  onClick={handlePredict}
                  disabled={loading}
                  className="w-full relative overflow-hidden group bg-white text-black font-semibold text-lg py-4 px-8 rounded-xl transition-all hover:bg-neutral-200 active:scale-[0.98] disabled:opacity-70 disabled:active:scale-100"
                >
                  {loading ? (
                    <span className="flex items-center justify-center gap-2">
                       <Loader2 className="w-5 h-5 animate-spin" />
                       Analyzing Scan...
                    </span>
                  ) : (
                    "Analyze Image"
                  )}
                </button>
              </motion.div>
            )}
          </AnimatePresence>

          <AnimatePresence>
            {prediction && (
              <motion.div 
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="mt-6 flex flex-col gap-4"
              >
                <div className="p-6 rounded-2xl bg-indigo-500/10 border border-indigo-500/30 flex items-center gap-4">
                  <CheckCircle2 className="w-8 h-8 text-indigo-400 flex-shrink-0" />
                  <div className="flex-1">
                    <p className="text-indigo-200 text-sm font-medium mb-1">Analysis Complete</p>
                    <div className="flex justify-between items-end">
                      <h3 className="text-2xl font-semibold text-white">Prediction: <span className="text-indigo-400">{prediction}</span></h3>
                      <span className="text-indigo-300 font-medium">{confidence}% Confidence</span>
                    </div>
                  </div>
                </div>
                
                {allProbs && (
                  <div className="p-5 rounded-2xl bg-neutral-900/80 border border-neutral-800">
                    <p className="text-sm text-neutral-400 mb-3 font-medium uppercase tracking-wider">Detailed Probabilities</p>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                      {Object.entries(allProbs).map(([cls, prob]) => (
                        <div key={cls} className="bg-neutral-950 p-3 rounded-xl border border-neutral-800">
                          <p className="text-neutral-300 text-sm mb-1">{cls}</p>
                          <div className="flex items-center gap-3">
                            <div className="flex-1 h-2 bg-neutral-800 rounded-full overflow-hidden">
                              <div 
                                className="h-full bg-indigo-500 transition-all duration-1000 ease-out" 
                                style={{ width: `${prob}%` }}
                              />
                            </div>
                            <span className="text-xs font-mono text-neutral-400">{prob.toFixed(1)}%</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </motion.div>
            )}

            {error && (
              <motion.div 
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="mt-6 p-6 rounded-2xl bg-red-500/10 border border-red-500/30 flex items-center gap-4"
              >
                <AlertCircle className="w-8 h-8 text-red-400 flex-shrink-0" />
                <div>
                  <p className="text-red-200 text-sm font-medium mb-1">Error processing image</p>
                  <p className="text-white">{error}</p>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
          
        </div>
        
        <p className="text-center text-neutral-500 text-sm mt-8">
          Powered by PyTorch MobileNetV2 • Developed securely with local ML models
        </p>
      </motion.main>
    </div>
  );
}
