import { useState, useEffect, useRef } from 'react'

function App() {
  const [status, setStatus] = useState(null)
  const [history, setHistory] = useState([])
  const [imageKey, setImageKey] = useState(Date.now())
  const [intervalSec, setIntervalSec] = useState(5)
  const [iterations, setIterations] = useState(20)
  const [message, setMessage] = useState("")

  const fileInputs = [useRef(), useRef(), useRef(), useRef()]

  const fetchStatus = async () => {
    try {
      const res = await fetch("/analysis_status")
      const data = await res.json()
      setStatus(data)
      if (data.running || data.has_results) {
        fetchHistory()
      }
    } catch (e) {
      console.error(e)
    }
  }

  const fetchHistory = async () => {
    try {
      const res = await fetch("/results_history")
      const data = await res.json()
      setHistory((data.history || []).slice().reverse())
    } catch (e) {
      console.error(e)
    }
  }

  useEffect(() => {
    fetchStatus()
    const intv = setInterval(fetchStatus, 2000)
    return () => clearInterval(intv)
  }, [])

  useEffect(() => {
    if (status?.last_update) {
      setImageKey(Date.now())
    }
  }, [status?.last_update])

  const handleUpload = async () => {
    const formData = new FormData()
    let hasFile = false
    const keys = ['video-tl', 'video-tr', 'video-bl', 'video-br']
    keys.forEach((key, idx) => {
      const file = fileInputs[idx].current.files[0]
      if (file) {
        formData.append(key, file)
        hasFile = true
      }
    })

    if (!hasFile) {
      setMessage("Please select at least one video")
      return
    }

    setMessage("Uploading...")
    try {
      const res = await fetch("/upload_videos", {
        method: "POST",
        body: formData
      })
      const data = await res.json()
      setMessage(data.message)
    } catch (e) {
      setMessage("Upload failed")
    }
  }

  const handleStart = async () => {
    try {
      const res = await fetch("/start_analysis", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ interval: intervalSec, max_iterations: iterations })
      })
      const data = await res.json()
      setMessage(data.message)
      fetchStatus()
    } catch (e) {
      setMessage("Failed to start")
    }
  }

  const handleStop = async () => {
    try {
      await fetch("/stop_analysis", { method: "POST" })
      setMessage("Analysis stopped")
      fetchStatus()
    } catch (e) {
      setMessage("Failed to stop")
    }
  }

  return (
    <div className="min-h-screen bg-gray-100 p-8 font-sans">
      <div className="max-w-6xl mx-auto bg-white p-6 rounded shadow">
        <h1 className="text-3xl font-bold text-center text-blue-600 mb-6">Smart Traffic Flow Optimization</h1>
        
        {message && (
          <div className="bg-yellow-100 text-yellow-800 p-3 mb-4 rounded border border-yellow-200">
            {message}
          </div>
        )}

        <div className="grid grid-cols-2 gap-4 mb-6">
          {[1, 2, 3, 4].map((lane, i) => (
            <div key={lane} className="border p-4 rounded bg-gray-50 flex flex-col items-center">
              <h3 className="font-semibold mb-2">Lane {lane} Video</h3>
              <input type="file" ref={fileInputs[i]} accept="video/*" className="text-sm" />
            </div>
          ))}
        </div>
        
        <div className="flex justify-center mb-6">
          <button onClick={handleUpload} className="bg-blue-500 text-white px-6 py-2 rounded hover:bg-blue-600">
            Upload Videos
          </button>
        </div>

        <div className="border-t pt-6 mb-6">
          <h2 className="text-xl font-bold mb-4">Settings & Controls</h2>
          <div className="flex flex-wrap gap-4 items-end">
            <div>
              <label className="block text-sm mb-1">Interval (sec)</label>
              <input type="number" value={intervalSec} onChange={e => setIntervalSec(Number(e.target.value))} className="border p-2 rounded w-24" />
            </div>
            <div>
              <label className="block text-sm mb-1">Max Iterations</label>
              <input type="number" value={iterations} onChange={e => setIterations(Number(e.target.value))} className="border p-2 rounded w-24" />
            </div>
            <button onClick={handleStart} className="bg-green-500 text-white px-6 py-2 rounded hover:bg-green-600 font-bold">
              🚀 Start
            </button>
            <button onClick={handleStop} className="bg-red-500 text-white px-6 py-2 rounded hover:bg-red-600 font-bold">
              ⏹ Stop
            </button>
          </div>
        </div>

        {status && (status.running || status.has_results) && (
          <div className="mb-8">
            <h2 className="text-2xl font-bold mb-4">Live Camera Feeds</h2>
            <div className="grid grid-cols-2 gap-4">
              {[1, 2, 3, 4].map(lane => (
                <div key={lane} className="border p-2 rounded bg-black">
                  <h3 className="text-white text-center font-bold mb-2">Lane {lane}</h3>
                  <img 
                    src={`/static_results/lane${lane}.jpg?t=${imageKey}`} 
                    alt={`Lane ${lane}`} 
                    className="w-full h-auto rounded border border-gray-700"
                    onError={(e) => {
                      e.target.onerror = null;
                      e.target.src = `/static_results/lane${lane}_orig.jpg?t=${imageKey}`;
                    }}
                  />
                </div>
              ))}
            </div>
          </div>
        )}

        {status && (
          <div className="bg-gray-800 text-white p-4 rounded mb-6">
            <h2 className="text-lg font-bold">Status</h2>
            <p>Running: {status.running ? "Yes" : "No"}</p>
            <p>Iteration: {status.current_iteration} / {iterations}</p>
          </div>
        )}

        {history.length > 0 && (
          <div>
            <h2 className="text-2xl font-bold mb-4">Results History</h2>
            <div className="space-y-6">
              {history.map((resultData, iterationIdx) => (
                <div key={iterationIdx} className="border p-6 rounded bg-white shadow-sm">
                  <div className="flex justify-between items-center border-b pb-2 mb-4">
                    <h3 className="text-xl font-bold">Iteration {resultData.iteration || (history.length - iterationIdx)}</h3>
                    <span className="text-gray-500 text-sm">{resultData.timestamp}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-4">
                    {resultData.greens && resultData.greens.map((greenTime, i) => (
                      <div key={i} className="border p-4 rounded bg-gray-50">
                        <h4 className="text-lg font-bold mb-2">Lane {i + 1}</h4>
                        <p className="text-green-600 font-bold mb-2">Green Time: {greenTime}s</p>
                        <p>Cars: {resultData.counts[i]?.car || 0}</p>
                        <p>Trucks: {resultData.counts[i]?.truck || 0}</p>
                        <p>Bikes: {resultData.counts[i]?.motorcycle || 0}</p>
                        
                        <div className="mt-4">
                          <img 
                            src={`/static_results/lane${i+1}_iter${resultData.iteration || (history.length - iterationIdx)}.jpg?t=${resultData.timestamp}`} 
                            alt={`Lane ${i+1}`} 
                            className="w-full h-auto rounded border"
                            onError={(e) => {
                              // Fallback to latest image if iteration specific image is missing
                              if (!e.target.src.includes('_orig')) {
                                e.target.src = `/static_results/lane${i+1}.jpg?t=${resultData.timestamp}`
                              } else {
                                e.target.style.display = 'none'
                              }
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

      </div>
    </div>
  )
}

export default App
