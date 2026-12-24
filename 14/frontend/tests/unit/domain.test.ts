import { describe, expect, it, vi } from 'vitest'
import { ApiError, createApi, queryString } from '../../src/api'
import type { Candidate } from '../../src/api'
import { box, exactInput, fields } from '../../src/domain'
import { jobInterval } from '../../src/ui'

const stub: Candidate = {
  id:'fixture', page_id:'page', class_id:0, crop_sha256:null,
  prediction:{detection:{bbox_xyxy:[910,560,1450,710]}},
}

describe('coordinates and the canonical schema', () => {
  it('keeps canonical order and ten editable fields', () => {
    expect(fields.map(f=>f[0])).toEqual(['doc_date','vehicle_model','vehicle_plate','odometer_start','odometer_end',
      'distance_km','departure_time','return_time','working_hours','driver_name'])
  })
  it('converts an actual-size pixel rectangle and rejects invalid geometry', () => {
    expect(box(stub,3435,2409)).toEqual({x:910,y:560,width:540,height:150})
    expect(box(stub,1200,2409)).toBeNull()
    expect(box({...stub,prediction:{}},3435,2409)).toBeNull()
  })
  it('keeps exact decimal inputs as strings', () => {
    expect(exactInput(5,'000.2500')).toBe('000.2500')
    expect(exactInput(8,'61.50')).toBe('61.50')
    expect(exactInput(4,'125')).toBe(125)
    expect(()=>exactInput(5,'0,25')).toThrow()
    expect(()=>exactInput(3,'1.2')).toThrow()
  })
})
describe('queue and HTTP', () => {
  it('stops polling terminal jobs and limits backoff', () => {
    expect(jobInterval('pending')).toBe(2000)
    expect(jobInterval('processing',2)).toBe(8000)
    expect(jobInterval('processing',3)).toBe(false)
    expect(jobInterval('completed')).toBe(false)
    expect(jobInterval('failed')).toBe(false)
  })
  it('encodes filter values with false and zero', () => {
    expect(queryString({offset:0,has_errors:false,ignore:undefined})).toBe('?offset=0&has_errors=false')
  })
  it('handles unauthorized and keeps the token out of the URL', async () => {
    const fetcher=vi.spyOn(globalThis,'fetch').mockResolvedValueOnce(Response.json({detail:{code:'operator_auth_required'}},{status:401}))
    const logout=vi.fn()
    try {
      await expect(createApi('test-token',logout).dashboard()).rejects.toMatchObject({status:401})
      expect(logout).toHaveBeenCalledOnce()
      const [path,init]=fetcher.mock.calls[0]
      expect(path).toBe('/api/dashboard')
      expect(new Headers(init?.headers).get('Authorization')).toBe('Bearer test-token')
    } finally { fetcher.mockRestore() }
  })
  it('preserves the structured conflict code', async () => {
    const fetcher=vi.spyOn(globalThis,'fetch').mockResolvedValueOnce(Response.json({detail:{code:'stale_waybill_revision'}},{status:409}))
    try {
      await expect(createApi('test-token',vi.fn()).review('fixture','validate',{operation_id:'op',expected_revision:1,reason:'test'}))
        .rejects.toMatchObject({status:409,code:'stale_waybill_revision'})
    } finally { fetcher.mockRestore() }
  })
  it('rejects HTML from a protected image endpoint', async () => {
    const fetcher=vi.spyOn(globalThis,'fetch').mockResolvedValueOnce(new Response('<html></html>',{headers:{'Content-Type':'text/html'}}))
    try {
      await expect(createApi('test-token',vi.fn()).file('image','fixture')).rejects.toBeInstanceOf(ApiError)
    } finally { fetcher.mockRestore() }
  })
})
