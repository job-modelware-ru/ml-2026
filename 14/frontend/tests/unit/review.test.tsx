import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, expect, it, vi } from 'vitest'
import { createApi } from '../../src/api'
import type { Candidate, Validation } from '../../src/api'
import { CandidateDetails, Readiness, ValidationPanel } from '../../src/review-panels'
import { ApiContext, useBlob } from '../../src/ui'

function fixture(child: React.ReactNode, api=createApi('test-token',()=>{})) {
  return render(<ApiContext.Provider value={api}><QueryClientProvider client={new QueryClient({defaultOptions:{queries:{retry:false}}})}>
    {child}</QueryClientProvider></ApiContext.Provider>)
}
const v:Validation={
  validation_id:'snapshot',waybill_id:'fixture',revision:0,review_status:'draft',version:'validation-v1',reason:'initial',
  confirmation_readiness:{can_confirm:false,missing_required_fields:['vehicle_model'],unconfirmed_fields:['driver_name']},field_review:{},
  results:[{rule_code:'V009',status:'not_evaluated',severity:'warning',explanation:'insufficient_verified_history'},
    {rule_code:'V012',status:'not_evaluated',severity:'info',explanation:'rule_disabled'}],
}
afterEach(()=>{cleanup();vi.restoreAllMocks();vi.unstubAllGlobals()})

it('uses server readiness and translates missing fields',()=>{
  fixture(<Readiness v={v}/>)
  expect(screen.getByText('Требуется проверка')).toBeTruthy()
  expect(screen.getByText(/Марка и модель/)).toBeTruthy()
})
it('distinguishes not evaluated from disabled',async()=>{
  fixture(<ValidationPanel id="fixture" current={v} select={vi.fn()}/>)
  expect(screen.getByText('Не проверено')).toBeTruthy()
  expect(screen.getByText('Отключено')).toBeTruthy()
  await userEvent.setup().click(screen.getByText('Непрерывность одометра'))
  expect(screen.getByText(/Недостаточно подтверждённых/)).toBeTruthy()
})
it('reports missing crop and null HTR confidence',()=>{
  const candidate:Candidate={id:'fixture',page_id:'page',class_id:0,crop_sha256:null,
    prediction:{recognition:{raw_text:'<b>test</b>',recognition_confidence:null},detection:{confidence:.91}}}
  const tree=fixture(<CandidateDetails candidate={candidate}/>)
  expect(screen.getByText('Кроп недоступен')).toBeTruthy()
  expect(screen.getByText('Оценка недоступна')).toBeTruthy()
  expect(screen.getByText('<b>test</b>')).toBeTruthy()
  expect(tree.container.querySelector('b')).toBeNull()
})
it('releases the Blob URL when the binary preview closes',async()=>{
  const original=globalThis.URL
  const url=vi.fn(()=> 'blob:fixture')
  const revoke=vi.fn()
  vi.stubGlobal('URL',Object.assign(class extends original {},{createObjectURL:url,revokeObjectURL:revoke}))
  const api=createApi('test-token',()=>{})
  vi.spyOn(api,'file').mockResolvedValue(new Blob(['PNG'],{type:'image/png'}))
  function Binary() {return <p>{useBlob('image','page').url}</p>}
  const tree=fixture(<Binary/>,api)
  await waitFor(()=>expect(screen.getByText('blob:fixture')).toBeTruthy())
  tree.unmount()
  expect(revoke).toHaveBeenCalledWith('blob:fixture')
})
