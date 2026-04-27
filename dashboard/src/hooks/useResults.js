import { useState, useEffect } from 'react'

// Path to your exported results JSON.
// In dev: place results.json in dashboard/public/results.json
// OR change this to an absolute path / API endpoint.
const RESULTS_PATH = '/results.json'

export function useResults() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch(RESULTS_PATH)
      .then(r => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        return r.json()
      })
      .then(json => {
        setData(json)
        setLoading(false)
      })
      .catch(e => {
        setError(e.message)
        setLoading(false)
      })
  }, [])

  return { data, loading, error }
}
