import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { MetricDisplay, ValueDisplay } from '../../src/analytics'

afterEach(cleanup)

it('distinguishes known zero from a missing number',()=>{
  const base={included:1,total:2,excluded:1,status:'partial' as const, exclusion_reasons:{missing:1},
    provenance:{resolver:1},preliminary:true}
  render(<><MetricDisplay name="reported_distance_km" metric={{...base,value:'0'}}/>
    <MetricDisplay name="reported_working_minutes" metric={{...base,value:null,included:0,excluded:2,status:'unresolved'}}/></>)
  expect(screen.getByText('0 км')).toBeTruthy()
  expect(screen.getByText('Не распознано')).toBeTruthy()
  expect(screen.getByText('Частичные данные · учтено 1 из 2')).toBeTruthy()
  expect(screen.getByText('Предварительно')).toBeTruthy()
})

it('distinguishes unresolved conflict and historical operator confirmation',()=>{
  render(<><ValueDisplay item={{status:'conflict',value:null}}/>
    <ValueDisplay item={{status:'confirmed',value:'2025-01-01',source:'operator',preliminary:false}}/></>)
  expect(screen.getByText('Неоднозначно')).toBeTruthy()
  expect(screen.getByText('Подтверждено оператором')).toBeTruthy()
})
